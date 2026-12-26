#!/usr/bin/env python3
"""
Multilingual QA Evaluation (TyDiQA-GoldP: Arabic, Korean, Finnish, Russian)
===========================================================================================
Evaluates exact-weight output masking and Expected Mass retention on official
multilingual TyDiQA-GoldP across four typologically distinct scripts:

  PART A: Exact-Weight 2x2 (Native / Input Split / Output Split / Both Split) on official
          TyDiQA-GoldP validation (n=250 per language x 4 typologically diverse languages:
          Arabic, Korean, Finnish, Russian = 1,000 items/model) across TWO model families:
            1. Llama-3.1-8B-Instruct (BPE 128k) masked by real V_base \\ V_Mistral32k
            2. Qwen2.5-7B-Instruct   (BPE 152k) masked by real V_base \\ V_Mistral32k
          Plus Eq. (1) Forced Split-Prefix Continuation Probes harvested directly from
          TyDiQA gold answers (Cond. Top-1, Unbiased Greedy, +15 Uniform Script Bias).

  PART B: Full-Softmax Expected Mass Retention vs. Top-1 Argmax & Corpus Frequency
          at B=1,000 and B=3,000 on Llama-3.1-8B-Instruct across Arabic, Korean, Finnish,
          and Russian TyDiQA-GoldP (n=250 each), calibrated strictly on 150 DISJOINT
          TyDiQA train passages per language (hard-asserted 0% question/context overlap!).

All intermediate results are saved atomically after every language/arm.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import string
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem

OUT_JSON = OUT_DIR / "tydiqa_multilingual_audit_results.json"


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


def _paired_boot_mean_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 2027) -> Dict:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    d = va - vb
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_a_pct": round(float(va.mean() * 100.0), 2),
        "mean_b_pct": round(float(vb.mean() * 100.0), 2),
        "diff_pp": round(float(d.mean() * 100.0), 2),
        "boot_95ci_pp": [round(float(lo), 2), round(float(hi), 2)],
    }


# ---------------------------------------------------------------------------
# Script predicates & normalization
# ---------------------------------------------------------------------------
def _is_arabic_ch(c: str) -> bool:
    o = ord(c)
    return (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF)


def _is_hangul_ch(c: str) -> bool:
    o = ord(c)
    return (0xAC00 <= o <= 0xD7A3) or (0x1100 <= o <= 0x11FF) or (0x3130 <= o <= 0x318F)


def _is_cyrillic_ch(c: str) -> bool:
    o = ord(c)
    return (0x0400 <= o <= 0x04FF) or (0x0500 <= o <= 0x052F)


def _is_latin_alpha(c: str) -> bool:
    return c.isalpha() and ("LATIN" in unicodedata.name(c, ""))


LANG_CFG = {
    "arabic": {"pred": _is_arabic_ch, "min_chars": 2},
    "korean": {"pred": _is_hangul_ch, "min_chars": 2},
    "finnish": {"pred": _is_latin_alpha, "min_chars": 4},
    "russian": {"pred": _is_cyrillic_ch, "min_chars": 2},
}


def normalize_answer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").strip().lower()
    # Strip quotes / punctuation on edges and inside
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def score_qa_item(pred: str, golds: List[str]) -> Dict[str, float]:
    # Take first line / strip trailing chatter
    pred_clean = (pred or "").strip().split("\n")[0].strip()
    p_norm = normalize_answer(pred_clean)
    best_em = 0.0
    best_tok_f1 = 0.0
    best_char_f1 = 0.0
    for g in golds:
        g_norm = normalize_answer(g)
        if not g_norm:
            continue
        em = 1.0 if p_norm == g_norm else 0.0
        # Token F1
        pt = p_norm.split()
        gt = g_norm.split()
        if pt and gt:
            common = sum((Counter(pt) & Counter(gt)).values())
            tok_f1 = (2.0 * common / (len(pt) + len(gt))) if common > 0 else 0.0
        else:
            tok_f1 = 1.0 if (not pt and not gt) else 0.0
        # Char F1 (no spaces — fair for Korean/Arabic/Finnish morphology)
        pc = list(p_norm.replace(" ", ""))
        gc_ = list(g_norm.replace(" ", ""))
        if pc and gc_:
            common_c = sum((Counter(pc) & Counter(gc_)).values())
            char_f1 = (2.0 * common_c / (len(pc) + len(gc_))) if common_c > 0 else 0.0
        else:
            char_f1 = 1.0 if (not pc and not gc_) else 0.0
        if em > best_em:
            best_em = em
        if tok_f1 > best_tok_f1:
            best_tok_f1 = tok_f1
        if char_f1 > best_char_f1:
            best_char_f1 = char_f1
    gold_min_len = min((len(normalize_answer(g).replace(" ", "")) for g in golds if normalize_answer(g)), default=1)
    pred_len = len(p_norm.replace(" ", ""))
    truncated = 1.0 if (pred_len == 0 or pred_len < 0.5 * gold_min_len) else 0.0
    return {
        "em": best_em,
        "tok_f1": best_tok_f1,
        "char_f1": best_char_f1,
        "truncated": truncated,
        "empty": 1.0 if pred_len == 0 else 0.0,
    }


def load_tydiqa_splits(langs: List[str], n_eval: int = 250, n_cal: int = 150) -> Tuple[Dict[str, List[Dict]], Dict[str, List[Dict]]]:
    val_ds = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="validation")
    tr_ds = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="train")
    eval_by_lang: Dict[str, List[Dict]] = {l: [] for l in langs}
    cal_by_lang: Dict[str, List[Dict]] = {l: [] for l in langs}
    eval_q_set: Dict[str, Set[str]] = {l: set() for l in langs}
    eval_ctx_set: Dict[str, Set[str]] = {l: set() for l in langs}

    for row in val_ds:
        lang = row["id"].split("-")[0]
        if lang in eval_by_lang and len(eval_by_lang[lang]) < n_eval:
            golds = [a for a in row["answers"]["text"] if a and a.strip()]
            if not golds:
                continue
            item = {
                "id": row["id"],
                "title": row["title"],
                "context": row["context"],
                "question": row["question"],
                "answers": golds,
            }
            eval_by_lang[lang].append(item)
            eval_q_set[lang].add(normalize_answer(row["question"]))
            eval_ctx_set[lang].add(normalize_answer(row["context"][:200]))

    for row in tr_ds:
        lang = row["id"].split("-")[0]
        if lang in cal_by_lang and len(cal_by_lang[lang]) < n_cal:
            qn = normalize_answer(row["question"])
            cn = normalize_answer(row["context"][:200])
            if qn in eval_q_set[lang] or cn in eval_ctx_set[lang]:
                continue
            cal_by_lang[lang].append({
                "id": row["id"],
                "context": row["context"],
                "question": row["question"],
                "answers": [a for a in row["answers"]["text"] if a and a.strip()],
            })

    for l in langs:
        assert len(eval_by_lang[l]) >= min(200, n_eval), f"Too few eval items for {l}: {len(eval_by_lang[l])}"
        # Hard assert 0 overlap between cal and eval
        cal_qs = {normalize_answer(x["question"]) for x in cal_by_lang[l]}
        assert len(cal_qs & eval_q_set[l]) == 0, f"Overlap detected in {l}!"
    return eval_by_lang, cal_by_lang


def build_prompt_ids(tok, item: Dict, max_ctx_chars: int = 1800) -> List[int]:
    ctx = item["context"][:max_ctx_chars]
    user_msg = (
        f"Passage:\n{ctx}\n\n"
        f"Question: {item['question']}\n\n"
        f"Extract the exact short answer span directly from the passage in the same language as the question. "
        f"Output ONLY the answer span with no explanation."
    )
    msgs = [{"role": "user", "content": user_msg}]
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok.encode(txt, add_special_tokens=False)
    return tok.encode(user_msg + "\nAnswer:", add_special_tokens=True)


def build_real_donor_mask(
    tok_base,
    tok_donor,
    Vb: int,
    lang: str,
) -> Tuple[Set[int], Set[int], Dict[str, int]]:
    """
    Build real cross-tokenizer mask M_lang subset of V_base \\ V_donor for tokens
    with >= min_chars script characters, strictly preserving ALL single-char and
    byte-fallback tokens so every string remains 100% constructible under exact weights!
    """
    Vlim = min(Vb, len(tok_base))
    donor_surfs = set()
    for tid in range(len(tok_donor)):
        s = decode_piece_surface_fixed(tok_donor, tid)
        if s:
            donor_surfs.add(s)

    pred = LANG_CFG[lang]["pred"]
    min_c = LANG_CFG[lang]["min_chars"]

    masked_ids: Set[int] = set()
    single_script_ids: Set[int] = set()
    all_multi_native = 0
    for tid in range(Vlim):
        s = decode_piece_surface_fixed(tok_base, tid)
        if not s:
            continue
        sc = sum(1 for ch in s if pred(ch))
        if sc == 1 and len(s.strip()) <= 1:
            single_script_ids.add(tid)
        if sc >= min_c:
            all_multi_native += 1
            if s not in donor_surfs:
                masked_ids.add(tid)

    # Also build fallback encoding map (character/byte -> unmasked token IDs)
    stats = {
        "n_native_multi_script": all_multi_native,
        "n_masked_missing_in_mistral32k": len(masked_ids),
        "n_single_script_tokens": len(single_script_ids),
        "pct_native_multi_masked": round(100.0 * len(masked_ids) / max(1, all_multi_native), 2),
    }
    return masked_ids, single_script_ids, stats


def build_unmasked_fallback_splitter(tok, masked_ids: Set[int]) -> Callable[[int], List[int]]:
    """Replace any masked token ID by re-encoding its surface piece-by-piece using ONLY unmasked IDs."""
    cache: Dict[int, List[int]] = {}
    # Pre-index single-byte fallback tokens if present (Llama-3 / Qwen2.5 BPE have all 256 byte tokens!)
    byte_tok_map: Dict[bytes, int] = {}
    for tid in range(len(tok)):
        if tid in masked_ids:
            continue
        s = decode_piece_surface_fixed(tok, tid)
        if s and len(s.encode("utf-8")) == 1:
            b = s.encode("utf-8")
            if b not in byte_tok_map:
                byte_tok_map[b] = tid

    def split_tid(tid: int) -> List[int]:
        if tid not in masked_ids:
            return [tid]
        if tid in cache:
            return cache[tid]
        surf = decode_piece_surface_fixed(tok, tid)
        if not surf:
            cache[tid] = [tid]
            return [tid]
        out: List[int] = []
        # Try per-character encoding first
        for ch in surf:
            c_ids = tok.encode(ch, add_special_tokens=False)
            if c_ids and all(x not in masked_ids for x in c_ids):
                out.extend(c_ids)
            else:
                # Byte fallback
                raw_b = ch.encode("utf-8")
                ok_b = True
                b_ids = []
                for bi in range(len(raw_b)):
                    bb = raw_b[bi : bi + 1]
                    if bb in byte_tok_map:
                        b_ids.append(byte_tok_map[bb])
                    else:
                        ok_b = False
                        break
                if ok_b and b_ids:
                    out.extend(b_ids)
                else:
                    # Last resort: keep original if impossible (should never happen on byte-BPE)
                    out.extend(c_ids if c_ids else [tid])
        cache[tid] = out if out else [tid]
        return cache[tid]

    return split_tid


def split_seq_ids(ids: List[int], splitter: Callable[[int], List[int]]) -> List[int]:
    out: List[int] = []
    for t in ids:
        out.extend(splitter(t))
    return out


@torch.no_grad()
def greedy_generate_masked(
    mod,
    tok,
    prompt_id_lists: List[List[int]],
    ban_ids: Optional[Set[int]],
    eos_ids: Set[int],
    pad_id: int,
    device: torch.device,
    max_new_tokens: int = 48,
    bs: int = 50,
) -> List[str]:
    Vb = mod.get_output_embeddings().weight.shape[0]
    ban_t = None
    if ban_ids:
        ban_list = [i for i in ban_ids if 0 <= i < Vb]
        if ban_list:
            ban_t = torch.tensor(ban_list, dtype=torch.long, device=device)

    preds: List[str] = []
    for s0 in range(0, len(prompt_id_lists), bs):
        batch = prompt_id_lists[s0 : s0 + bs]
        B = len(batch)
        ml = max(len(x) for x in batch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(batch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1

        out = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        if ban_t is not None:
            logits.index_fill_(1, ban_t, -1e9)
        nxt = logits.argmax(dim=-1)

        gen: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        for bi in range(B):
            t = int(nxt[bi].item())
            if t in eos_ids:
                done[bi] = True
            else:
                gen[bi].append(t)

        cur_mask = msk
        for _ in range(max_new_tokens - 1):
            if all(done):
                break
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = mod(input_ids=nxt.unsqueeze(1), attention_mask=cur_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            if ban_t is not None:
                logits.index_fill_(1, ban_t, -1e9)
            nxt = logits.argmax(dim=-1)
            for bi in range(B):
                if not done[bi]:
                    t = int(nxt[bi].item())
                    if t in eos_ids:
                        done[bi] = True
                    else:
                        gen[bi].append(t)

        for g in gen:
            preds.append(tok.decode(g, skip_special_tokens=True))
    return preds


@torch.no_grad()
def run_forced_split_prefix_probe(
    mod,
    tok,
    items: List[Dict],
    masked_ids: Set[int],
    lang: str,
    pad_id: int,
    device: torch.device,
    max_probes: int = 100,
    bias_beta: float = 15.0,
) -> Dict:
    """
    Harvest real multi-character gold answer tokens from TyDiQA items, force split after
    their first retained piece inside a natural copy/answer prefix, and measure Eq. (1):
    P(script|h), Cond Top-1, Unbiased Greedy, and +Uniform Script Bias recovery.
    """
    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    pred_ch = LANG_CFG[lang]["pred"]

    # Unmasked tokens that start with or are valid script continuation pieces (single-char / byte-level)
    script_cont_ids = []
    for tid in range(Vlim):
        if tid in masked_ids:
            continue
        s = decode_piece_surface_fixed(tok, tid)
        if s and any(pred_ch(c) for c in s):
            script_cont_ids.append(tid)
    # Also include raw UTF-8 continuation byte tokens for multi-byte UTF-8 scripts (Korean/Arabic/Russian)
    if lang in ("arabic", "korean", "russian"):
        # Check if byte tokens are used when encoding individual characters
        byte_cont = set(script_cont_ids)
        for item in items[:60]:
            for g in item["answers"][:1]:
                for ch in g:
                    if pred_ch(ch):
                        for tid in tok.encode(ch, add_special_tokens=False):
                            if tid not in masked_ids:
                                byte_cont.add(tid)
        script_cont_ids = sorted(byte_cont)

    sc_t = torch.tensor(script_cont_ids, dtype=torch.long, device=device)
    ban_t = torch.tensor(sorted(i for i in masked_ids if i < Vb), dtype=torch.long, device=device)

    probes = []
    seen_words = set()
    for it in items:
        if len(probes) >= max_probes:
            break
        ans = it["answers"][0].strip()
        if not ans:
            continue
        tids = tok.encode(ans, add_special_tokens=False)
        # Find a masked multi-char token in the gold answer
        target_word = None
        for t in tids:
            if t in masked_ids:
                w = decode_piece_surface_fixed(tok, t).strip()
                if w and w not in seen_words and sum(1 for c in w if pred_ch(c)) >= LANG_CFG[lang]["min_chars"]:
                    # Split into single characters
                    chars = list(w)
                    if len(chars) >= 2:
                        prefix_ch = chars[0] if len(chars) <= 3 else "".join(chars[:2])
                        gold_next_ch = chars[len(prefix_ch)]
                        p_ids = tok.encode(prefix_ch, add_special_tokens=False)
                        g_ids = tok.encode(gold_next_ch, add_special_tokens=False)
                        if p_ids and g_ids and all(x not in masked_ids for x in p_ids) and g_ids[0] in set(script_cont_ids):
                            seen_words.add(w)
                            target_word = (w, prefix_ch, g_ids[0])
                            break
        if target_word is not None:
            w, pref, gold_tid = target_word
            prompt_txt = f"Repeat the exact word {w}: "
            base_ids = tok.encode(prompt_txt, add_special_tokens=True)
            pref_ids = tok.encode(pref, add_special_tokens=False)
            probes.append((base_ids + pref_ids, gold_tid, w))

    if not probes:
        return {"n_probes": 0}

    unbiased_ok, cond_ok, bias_ok, p_script_list = [], [], [], []
    bs = 50
    for s0 in range(0, len(probes), bs):
        ch = probes[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x[0]) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, (seq, _, _) in enumerate(ch):
            inp[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            msk[bi, ml - len(seq) :] = 1
        logits = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, -1, :].float()
        logits.index_fill_(1, ban_t, -1e9)
        probs = F.softmax(logits, dim=-1)
        p_sc = probs[:, sc_t].sum(dim=-1)
        top1 = logits.argmax(dim=-1)
        cond_idx = logits[:, sc_t].argmax(dim=-1)
        cond_tid = sc_t[cond_idx]
        z_b = logits.clone()
        z_b[:, sc_t] += bias_beta
        top1_b = z_b.argmax(dim=-1)

        for bi, (_, gtid, _) in enumerate(ch):
            unbiased_ok.append(1 if int(top1[bi].item()) == gtid else 0)
            cond_ok.append(1 if int(cond_tid[bi].item()) == gtid else 0)
            bias_ok.append(1 if int(top1_b[bi].item()) == gtid else 0)
            p_script_list.append(float(p_sc[bi].item()) * 100.0)

    return {
        "n_probes": len(probes),
        "n_script_cont_tokens": len(script_cont_ids),
        "cond_top1_pct": round(float(np.mean(cond_ok) * 100.0), 2),
        "unbiased_top1_pct": round(float(np.mean(unbiased_ok) * 100.0), 2),
        "plus_bias_top1_pct": round(float(np.mean(bias_ok) * 100.0), 2),
        "bias_gain_pp": round(float((np.mean(bias_ok) - np.mean(unbiased_ok)) * 100.0), 2),
        "p_script_mean_pct": round(float(np.mean(p_script_list)), 2),
        "mcnemar_bias_vs_unbiased": _paired_mcnemar_exact(bias_ok, unbiased_ok),
    }


@torch.no_grad()
def compute_retention_scores_tydiqa(
    mod,
    tok,
    cal_items: List[Dict],
    masked_ids: Set[int],
    device: torch.device,
    max_seq_len: int = 512,
) -> Dict[str, List[int]]:
    """
    Score missing native tokens in `masked_ids` over disjoint TyDiQA train calibration passages
    using three methods:
      1. corpus_freq:    raw occurrence count in calibration documents
      2. top1_argmax:    count of positions where token is argmax of P_B(. | h_{c,t})
      3. expected_mass:  sum_{c,t} P_B(a | h_{c,t}) across all calibration positions
    """
    Vb = mod.get_output_embeddings().weight.shape[0]
    m_list = sorted(i for i in masked_ids if 0 <= i < Vb)
    m_t = torch.tensor(m_list, dtype=torch.long, device=device)
    m_set = set(m_list)

    freq_counts = Counter()
    top1_counts = torch.zeros(Vb, dtype=torch.float64, device=device)
    exp_mass = torch.zeros(len(m_list), dtype=torch.float64, device=device)

    total_pos = 0
    for it in cal_items:
        txt = f"{it['context']}\n{it['question']}\n{' '.join(it['answers'][:1])}"
        ids = tok.encode(txt, add_special_tokens=False)[:max_seq_len]
        if len(ids) < 4:
            continue
        for tid in ids:
            if tid in m_set:
                freq_counts[tid] += 1
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        logits = mod(input_ids=inp, use_cache=False).logits[0].float()  # [T, Vb]
        probs = F.softmax(logits, dim=-1)
        exp_mass += probs[:, m_t].sum(dim=0).double()
        top1 = logits.argmax(dim=-1)
        ones = torch.ones_like(top1, dtype=torch.float64)
        top1_counts.scatter_add_(0, top1, ones)
        total_pos += len(ids) - 1

    em_cpu = exp_mass.cpu().numpy()
    t1_cpu = top1_counts[m_t].cpu().numpy()
    fr_cpu = np.array([freq_counts.get(tid, 0) for tid in m_list], dtype=np.float64)

    order_em = [m_list[i] for i in np.argsort(-em_cpu)]
    order_t1 = [m_list[i] for i in np.argsort(-t1_cpu)]
    order_fr = [m_list[i] for i in np.argsort(-fr_cpu)]
    return {
        "expected_mass_ranked": order_em,
        "top1_argmax_ranked": order_t1,
        "corpus_freq_ranked": order_fr,
        "cal_positions": total_pos,
        "n_masked_pool": len(m_list),
    }


def gold_masked_coverage(tok, items: List[Dict], masked_ids: Set[int], retained: Set[int]) -> float:
    total = 0
    covered = 0
    for it in items:
        tids = tok.encode(it["answers"][0], add_special_tokens=False)
        for t in tids:
            if t in masked_ids:
                total += 1
                if t in retained:
                    covered += 1
    return round(100.0 * covered / max(1, total), 2)


def evaluate_predictions(preds: List[str], items: List[Dict]) -> Dict:
    ems, tok_f1s, char_f1s, truncs, empties = [], [], [], [], []
    for p, it in zip(preds, items):
        sc = score_qa_item(p, it["answers"])
        ems.append(sc["em"])
        tok_f1s.append(sc["tok_f1"])
        char_f1s.append(sc["char_f1"])
        truncs.append(sc["truncated"])
        empties.append(sc["empty"])
    return {
        "n": len(items),
        "em_pct": round(float(np.mean(ems) * 100.0), 2),
        "tok_f1_pct": round(float(np.mean(tok_f1s) * 100.0), 2),
        "char_f1_pct": round(float(np.mean(char_f1s) * 100.0), 2),
        "truncated_pct": round(float(np.mean(truncs) * 100.0), 2),
        "empty_pct": round(float(np.mean(empties) * 100.0), 2),
        "em_hits": [int(x) for x in ems],
        "char_f1_vals": [round(float(x), 4) for x in char_f1s],
    }


def strip_raw(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if k not in ("em_hits", "char_f1_vals")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", default="arabic,korean,finnish,russian")
    parser.add_argument("--n-eval", type=int, default=250)
    parser.add_argument("--n-cal", type=int, default=150)
    parser.add_argument("--bs", type=int, default=50)
    args = parser.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "tydiqa_multilingual_audit"
    results["config"] = {"langs": langs, "n_eval": args.n_eval, "n_cal": args.n_cal, "donor_mask": "Mistral-7B-Instruct-v0.3"}

    eval_by_lang, cal_by_lang = load_tydiqa_splits(langs, n_eval=args.n_eval, n_cal=args.n_cal)
    tok_mistral = AutoTokenizer.from_pretrained(resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3"), local_files_only=LOCAL_FILES_ONLY)

    models = [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct", True),   # run Part A + Part B
        ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", False),           # run Part A
    ]

    for mtag, mname, run_retention in models:
        m_res = results.setdefault(mtag, {})
        if m_res.get("_done"):
            print(f"[SKIP] {mtag} already done.", flush=True)
            continue

        print("=" * 78, flush=True)
        print(f"[EXP] Loading {mtag} ({mname})", flush=True)
        print("=" * 78, flush=True)
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

        for lang in langs:
            l_res = m_res.setdefault(lang, {})
            if l_res.get("_done"):
                print(f"  [SKIP] {mtag}/{lang} already done.", flush=True)
                continue
            t0 = time.time()
            items = eval_by_lang[lang]
            cal_items = cal_by_lang[lang]
            masked_ids, single_ids, mask_stats = build_real_donor_mask(tok, tok_mistral, Vb, lang)
            splitter = build_unmasked_fallback_splitter(tok, masked_ids)
            print(f"\n  [{mtag} | {lang}] n={len(items)} | mask_stats={mask_stats}", flush=True)

            native_prompts = [build_prompt_ids(tok, it) for it in items]
            split_prompts = [split_seq_ids(p, splitter) for p in native_prompts]

            # 1. Exact-weight 2x2
            p_nat = greedy_generate_masked(mod, tok, native_prompts, None, eos_set, pad_id, device, max_new_tokens=48, bs=args.bs)
            p_inp = greedy_generate_masked(mod, tok, split_prompts, None, eos_set, pad_id, device, max_new_tokens=48, bs=args.bs)
            p_out = greedy_generate_masked(mod, tok, native_prompts, masked_ids, eos_set, pad_id, device, max_new_tokens=48, bs=args.bs)
            p_bth = greedy_generate_masked(mod, tok, split_prompts, masked_ids, eos_set, pad_id, device, max_new_tokens=48, bs=args.bs)

            ev_nat = evaluate_predictions(p_nat, items)
            ev_inp = evaluate_predictions(p_inp, items)
            ev_out = evaluate_predictions(p_out, items)
            ev_bth = evaluate_predictions(p_bth, items)

            print(
                f"    EM:      Nat={ev_nat['em_pct']:.1f}% | Inp={ev_inp['em_pct']:.1f}% | Out={ev_out['em_pct']:.1f}% | Both={ev_bth['em_pct']:.1f}%",
                flush=True,
            )
            print(
                f"    Char-F1: Nat={ev_nat['char_f1_pct']:.1f}% | Inp={ev_inp['char_f1_pct']:.1f}% | Out={ev_out['char_f1_pct']:.1f}% | Both={ev_bth['char_f1_pct']:.1f}%",
                flush=True,
            )

            # 2. Forced split-prefix Eq. (1) probe
            probe_res = run_forced_split_prefix_probe(mod, tok, items, masked_ids, lang, pad_id, device)
            print(f"    Eq(1) Probe ({probe_res.get('n_probes',0)}): Cond={probe_res.get('cond_top1_pct')}% | Unb={probe_res.get('unbiased_top1_pct')}% | +Bias={probe_res.get('plus_bias_top1_pct')}%", flush=True)

            l_res["mask_stats"] = mask_stats
            l_res["exact_weight_2x2"] = {
                "native": strip_raw(ev_nat),
                "input_split": strip_raw(ev_inp),
                "output_split": strip_raw(ev_out),
                "both_split": strip_raw(ev_bth),
                "mcnemar_em_out_vs_nat": _paired_mcnemar_exact(ev_out["em_hits"], ev_nat["em_hits"]),
                "mcnemar_em_out_vs_inp": _paired_mcnemar_exact(ev_out["em_hits"], ev_inp["em_hits"]),
                "boot_charf1_out_vs_nat": _paired_boot_mean_ci(ev_out["char_f1_vals"], ev_nat["char_f1_vals"]),
                "boot_charf1_out_vs_inp": _paired_boot_mean_ci(ev_out["char_f1_vals"], ev_inp["char_f1_vals"]),
                "boot_charf1_both_vs_out": _paired_boot_mean_ci(ev_bth["char_f1_vals"], ev_out["char_f1_vals"]),
            }
            l_res["forced_prefix_probe"] = probe_res

            # 3. Part B: Expected Mass Retention on Llama-3.1 (disjoint TyDiQA train calibration)
            if run_retention and len(masked_ids) > 100:
                ret_scores = compute_retention_scores_tydiqa(mod, tok, cal_items, masked_ids, device)
                ret_block = {
                    "cal_docs": len(cal_items),
                    "cal_positions": ret_scores["cal_positions"],
                    "n_masked_pool": ret_scores["n_masked_pool"],
                    "budgets": {},
                }
                for B in [1000, 3000]:
                    if B >= len(masked_ids):
                        continue
                    b_res = {}
                    arm_evals = {}
                    for m_key, r_key in [
                        ("corpus_freq", "corpus_freq_ranked"),
                        ("top1_argmax", "top1_argmax_ranked"),
                        ("expected_mass", "expected_mass_ranked"),
                    ]:
                        keep_set = set(ret_scores[r_key][:B])
                        cur_ban = masked_ids - keep_set
                        cov = gold_masked_coverage(tok, items, masked_ids, keep_set)
                        pr = greedy_generate_masked(mod, tok, native_prompts, cur_ban, eos_set, pad_id, device, max_new_tokens=48, bs=args.bs)
                        ev = evaluate_predictions(pr, items)
                        arm_evals[m_key] = ev
                        b_res[m_key] = {**strip_raw(ev), "gold_masked_cov_pct": cov}
                    b_res["mcnemar_em_exp_vs_strict"] = _paired_mcnemar_exact(arm_evals["expected_mass"]["em_hits"], ev_out["em_hits"])
                    b_res["mcnemar_em_exp_vs_top1"] = _paired_mcnemar_exact(arm_evals["expected_mass"]["em_hits"], arm_evals["top1_argmax"]["em_hits"])
                    b_res["boot_charf1_exp_vs_strict"] = _paired_boot_mean_ci(arm_evals["expected_mass"]["char_f1_vals"], ev_out["char_f1_vals"])
                    b_res["boot_charf1_exp_vs_top1"] = _paired_boot_mean_ci(arm_evals["expected_mass"]["char_f1_vals"], arm_evals["top1_argmax"]["char_f1_vals"])
                    b_res["boot_charf1_exp_vs_freq"] = _paired_boot_mean_ci(arm_evals["expected_mass"]["char_f1_vals"], arm_evals["corpus_freq"]["char_f1_vals"])
                    ret_block["budgets"][str(B)] = b_res
                    print(
                        f"    Retention B={B}: Strict={ev_out['char_f1_pct']:.1f} | Freq={b_res['corpus_freq']['char_f1_pct']:.1f} (cov {b_res['corpus_freq']['gold_masked_cov_pct']}%) | Top1={b_res['top1_argmax']['char_f1_pct']:.1f} (cov {b_res['top1_argmax']['gold_masked_cov_pct']}%) | ExpMass={b_res['expected_mass']['char_f1_pct']:.1f} (cov {b_res['expected_mass']['gold_masked_cov_pct']}%)",
                        flush=True,
                    )
                l_res["expected_mass_retention"] = ret_block

            l_res["elapsed_sec"] = round(time.time() - t0, 1)
            l_res["_done"] = True
            _save(results)

        m_res["_done"] = True
        _save(results)
        del mod
        clear_mem()

    print("\n[EXP] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
