#!/usr/bin/env python3
"""
Full-Benchmark Table 1 Panel A Verification Suite (Zero-Subsampling Audit)
==========================================================================
Standalone, atomic-resumable script that verifies all 5 subsampled rows of
Table 1 Panel A on their full official evaluation splits under locked
frozen-weight 2x2 protocols (Native / Input Split / Output Split / Both Split):

  1. llama31_tydiqa_ar   : Llama-3.1-8B-Instruct  | TyDiQA-GoldP Arabic full val (n=921)
                           Mistral-32k real mask, max_new_tokens=48, bs=64
  2. llama31_gsm8k       : Llama-3.1-8B-Instruct  | GSM8K full test (n=1,319)
                           Multi-digit mask, max_new_tokens=384, bs=64
  3. llama31_hotpotqa    : Llama-3.1-8B-Instruct  | HotpotQA distractor full val (n=7,405)
                           Mistral-32k real mask, max_new_tokens=32, bs=64
  4. olmo2_gsm8k         : OLMo-2-1124-7B-Inst.   | GSM8K full test (n=1,319)
                           Multi-digit mask, max_new_tokens=384, bs=64
  5. phi4_gsm8k          : Phi-4-14B              | GSM8K full test (n=1,319)
                           Multi-digit mask, max_new_tokens=384, bs=64

The remaining 3 rows of Table 1 Panel A (MGSM-zh n=250, MBPP-sanitized n=257,
and MGSM-Thai n=250) already cover 100% of their official test sets.

Usage (1x 80GB+ GPU):
  python3 src/table1_fullsets_verification.py

Optional flags:
  --smoke                Run tiny n=8 sanity check across selected tasks
  --tasks <csv>          Subset of tasks, e.g. llama31_tydiqa_ar,llama31_gsm8k
  --hotpot-n <int>       0 = full 7,405 (default); e.g. 500 for fast run
  --bs-gsm8k <int>       Batch size for 7B/8B GSM8K (default: 64)
  --bs-14b <int>         Batch size for Phi-4-14B GSM8K (default: 64; use 32 on 48GB GPU)
  --bs-qa <int>          Batch size for TyDiQA / HotpotQA (default: 64)
  --out-dir <path>       Output directory (default: ./results)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import string
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from core.eval_harness import LOCAL_BENCH_DIR
from core.experiment_utils import OUT_DIR as DEFAULT_OUT_DIR
from core.model_registry import LOCAL_CACHE_ROOTS as LOCAL_MODEL_ROOTS

GSM_PROMPT_FMT = (
    "Question: {q}\n"
    "Let's solve this step by step and end with '#### <number>'.\n"
    "Solution:"
)

SHORT_NAME_MAP = {
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "unsloth/Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "allenai/OLMo-2-1124-7B-Instruct": "OLMo-2-1124-7B-Instruct",
    "microsoft/phi-4": "phi-4",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B-Instruct-v0.3",
    "unsloth/mistral-7b-instruct-v0.3": "Mistral-7B-Instruct-v0.3",
}

UNGATED_MIRRORS = {
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3": "unsloth/mistral-7b-instruct-v0.3",
}

ALL_TASKS = [
    "llama31_tydiqa_ar",
    "llama31_gsm8k",
    "llama31_hotpotqa",
    "olmo2_gsm8k",
    "phi4_gsm8k",
]


# =============================================================================
# Atomic I/O, Memory, and Model Resolution
# =============================================================================
def clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json_atomic(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json_if_exists(path: Path) -> Dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def resolve_model_id(model_id: str) -> Tuple[str, bool]:
    """Return (path_or_repo_id, is_local_dir)."""
    if Path(model_id).exists():
        return model_id, True
    short = SHORT_NAME_MAP.get(model_id, model_id.split("/")[-1])
    for root in LOCAL_MODEL_ROOTS:
        cand = root / short
        if (cand / "config.json").exists():
            return str(cand), True
    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not has_token and model_id in UNGATED_MIRRORS:
        return UNGATED_MIRRORS[model_id], False
    return model_id, False


def load_tokenizer_robust(model_id: str):
    from transformers import AutoTokenizer

    resolved, is_local = resolve_model_id(model_id)
    try:
        return AutoTokenizer.from_pretrained(resolved, local_files_only=is_local)
    except Exception:
        # Fallback to ungated mirror if official gated repo fails without token
        if model_id in UNGATED_MIRRORS and resolved != UNGATED_MIRRORS[model_id]:
            return AutoTokenizer.from_pretrained(UNGATED_MIRRORS[model_id])
        return AutoTokenizer.from_pretrained(resolved)


def load_model_robust(model_id: str, dtype: torch.dtype, device: torch.device):
    from transformers import AutoModelForCausalLM

    resolved, is_local = resolve_model_id(model_id)
    print(f"  [Load Model] {model_id} -> {resolved} (local={is_local})", flush=True)
    kwargs = {"local_files_only": is_local}
    try:
        mod = AutoModelForCausalLM.from_pretrained(resolved, dtype=dtype, **kwargs)
    except TypeError:
        mod = AutoModelForCausalLM.from_pretrained(resolved, torch_dtype=dtype, **kwargs)
    except Exception:
        if model_id in UNGATED_MIRRORS and resolved != UNGATED_MIRRORS[model_id]:
            alt = UNGATED_MIRRORS[model_id]
            print(f"  [Load Fallback] Retrying via ungated mirror {alt}", flush=True)
            try:
                mod = AutoModelForCausalLM.from_pretrained(alt, dtype=dtype)
            except TypeError:
                mod = AutoModelForCausalLM.from_pretrained(alt, torch_dtype=dtype)
        else:
            try:
                mod = AutoModelForCausalLM.from_pretrained(resolved, dtype=dtype)
            except TypeError:
                mod = AutoModelForCausalLM.from_pretrained(resolved, torch_dtype=dtype)
    return mod.to(device).eval()


# =============================================================================
# Exact Statistical Tests (Matching Existing Suite)
# =============================================================================
def paired_mcnemar_exact(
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


def paired_boot_mean_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    d = va - vb
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "mean_a_pct": round(float(va.mean() * 100.0), 2),
        "mean_b_pct": round(float(vb.mean() * 100.0), 2),
        "diff_pp": round(float(d.mean() * 100.0), 2),
        "boot_95ci_pp": [round(float(lo), 2), round(float(hi), 2)],
    }


def slice_bias_check(hits: Sequence[int], prefix_k: int) -> Dict:
    from scipy.stats import fisher_exact

    h = np.asarray(hits, dtype=np.int64)
    if len(h) <= prefix_k:
        return {"n_full": int(len(h)), "full_pct": round(float(h.mean() * 100.0), 2)}
    a = h[:prefix_k]
    b = h[prefix_k:]
    table = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
    _, p_fisher = fisher_exact(table, alternative="two-sided")
    return {
        "n_full": int(len(h)),
        "full_pct": round(float(h.mean() * 100.0), 2),
        "prefix_n": int(len(a)),
        "prefix_pct": round(float(a.mean() * 100.0), 2),
        "remainder_n": int(len(b)),
        "remainder_pct": round(float(b.mean() * 100.0), 2),
        "prefix_minus_full_pp": round(float((a.mean() - h.mean()) * 100.0), 2),
        "prefix_minus_remainder_pp": round(float((a.mean() - b.mean()) * 100.0), 2),
        "fisher_p_two_sided": float(p_fisher),
    }


# =============================================================================
# Exact Tokenizer Surface, EOS, and Splitting Helpers (Bit-Identical to Suite)
# =============================================================================
def decode_piece_surface_fixed(tok, tid: int) -> str:
    """Exact surface string preserving leading spaces on SentencePiece `▁` runs."""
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
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"):
        tid = base_tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and 0 <= tid < V_b and tid != base_tok.unk_token_id:
            if tok_str in ("<|im_end|>", "<|endoftext|>") and "qwen" in str(getattr(base_tok, "name_or_path", "")).lower():
                cands.append(tid)
    return list(dict.fromkeys([x for x in cands if 0 <= x < V_b]))


def get_single_digit_map(tok, V: int) -> Dict[int, int]:
    mp: Dict[int, int] = {}
    for tid in range(min(V, len(tok))):
        s = decode_piece_surface_fixed(tok, tid)
        if s.isascii() and s.isdigit() and len(s) == 1:
            mp[int(s)] = tid
    return mp


def encode_native_split_digits(b_tok, sd_b: Dict[int, int], text: str) -> List[int]:
    parts = re.split(r"(\d+)", text)
    ids: List[int] = []
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            ids.extend(sd_b[int(ch)] for ch in part)
        else:
            ids.extend(b_tok.encode(part, add_special_tokens=False))
    return ids


def split_surface_greedy_retained(
    surf: str,
    surf_to_retained_id: Dict[str, int],
    fallback_encode_char: Callable[[str], List[int]],
    max_piece_len: int = 4,
) -> List[int]:
    out: List[int] = []
    i = 0
    n = len(surf)
    while i < n:
        matched = False
        hi = min(n, i + max_piece_len)
        for j in range(hi, i, -1):
            sub = surf[i:j]
            if sub in surf_to_retained_id:
                out.append(surf_to_retained_id[sub])
                i = j
                matched = True
                break
        if not matched:
            out.extend(fallback_encode_char(surf[i]))
            i += 1
    return out


# =============================================================================
# Exact Benchmark Parsers & Scorers (Bit-Identical to Existing Suite)
# =============================================================================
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


def normalize_squad_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_hotpot_first_line(raw_gen: str) -> str:
    txt = raw_gen.strip()
    if "\n" in txt:
        txt = txt.split("\n", 1)[0].strip()
    txt = re.sub(r"^(?:answer\s*:\s*)", "", txt, flags=re.IGNORECASE).strip()
    return txt


def compute_squad_em_f1(pred: str, gold: str) -> Tuple[int, float, float, int]:
    np_s = normalize_squad_answer(pred)
    ng_s = normalize_squad_answer(gold)
    em = int(np_s == ng_s and len(ng_s) > 0)
    contains = int(len(ng_s) > 0 and (ng_s in np_s))

    ptoks = np_s.split()
    gtoks = ng_s.split()
    if not ptoks and not gtoks:
        tf1 = 1.0
    elif not ptoks or not gtoks:
        tf1 = 0.0
    else:
        nsame = sum((Counter(ptoks) & Counter(gtoks)).values())
        tf1 = (2.0 * nsame / (len(ptoks) + len(gtoks))) if nsame > 0 else 0.0

    pchars = list(np_s.replace(" ", ""))
    gchars = list(ng_s.replace(" ", ""))
    if not pchars and not gchars:
        cf1 = 1.0
    elif not pchars or not gchars:
        cf1 = 0.0
    else:
        nsame_c = sum((Counter(pchars) & Counter(gchars)).values())
        cf1 = (2.0 * nsame_c / (len(pchars) + len(gchars))) if nsame_c > 0 else 0.0
    return em, tf1, cf1, contains


def detect_mid_word_truncation_en(pred: str, gold: str, min_word_len: int = 5) -> bool:
    pl = pred.lower()
    g_words = [w.lower() for w in re.findall(r"[A-Za-z]+", gold) if len(w) >= min_word_len]
    if not g_words:
        return False
    p_words = [w.lower() for w in re.findall(r"[A-Za-z]+", pl)]
    for gw in g_words:
        if gw in p_words:
            continue
        for pw in p_words:
            if 2 <= len(pw) < len(gw) and gw.startswith(pw):
                return True
    return False


def build_hotpot_gold_context(item: Dict) -> str:
    sf_titles = set(item["supporting_facts"]["title"])
    titles = item["context"]["title"]
    sents = item["context"]["sentences"]
    paras = []
    for t, ss in zip(titles, sents):
        if t in sf_titles:
            paras.append(f"{t}: " + "".join(ss).strip())
    if not paras:
        for t, ss in zip(titles[:2], sents[:2]):
            paras.append(f"{t}: " + "".join(ss).strip())
    return "\n".join(paras)


def is_arabic_ch(c: str) -> bool:
    o = ord(c)
    return (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF)


def normalize_tydiqa_answer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").strip().lower()
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        out.append(" " if (cat.startswith("P") or cat.startswith("S")) else ch)
    return " ".join("".join(out).split())


def score_tydiqa_item(pred: str, golds: List[str]) -> Dict[str, float]:
    pred_clean = (pred or "").strip().split("\n")[0].strip()
    p_norm = normalize_tydiqa_answer(pred_clean)
    best_em = 0.0
    best_tok_f1 = 0.0
    best_char_f1 = 0.0
    for g in golds:
        g_norm = normalize_tydiqa_answer(g)
        if not g_norm:
            continue
        em = 1.0 if p_norm == g_norm else 0.0
        pt, gt = p_norm.split(), g_norm.split()
        if pt and gt:
            common = sum((Counter(pt) & Counter(gt)).values())
            tok_f1 = (2.0 * common / (len(pt) + len(gt))) if common > 0 else 0.0
        else:
            tok_f1 = 1.0 if (not pt and not gt) else 0.0
        pc, gc_ = list(p_norm.replace(" ", "")), list(g_norm.replace(" ", ""))
        if pc and gc_:
            common_c = sum((Counter(pc) & Counter(gc_)).values())
            char_f1 = (2.0 * common_c / (len(pc) + len(gc_))) if common_c > 0 else 0.0
        else:
            char_f1 = 1.0 if (not pc and not gc_) else 0.0
        best_em = max(best_em, em)
        best_tok_f1 = max(best_tok_f1, tok_f1)
        best_char_f1 = max(best_char_f1, char_f1)
    gold_min_len = min(
        (len(normalize_tydiqa_answer(g).replace(" ", "")) for g in golds if normalize_tydiqa_answer(g)),
        default=1,
    )
    pred_len = len(p_norm.replace(" ", ""))
    truncated = 1.0 if (pred_len == 0 or pred_len < 0.5 * gold_min_len) else 0.0
    return {
        "em": best_em,
        "tok_f1": best_tok_f1,
        "char_f1": best_char_f1,
        "truncated": truncated,
        "empty": 1.0 if pred_len == 0 else 0.0,
    }


# =============================================================================
# Dataset Loaders (Local-First, HF Fallback)
# =============================================================================
def load_gsm8k_full() -> List[Dict]:
    for cand in [
        LOCAL_BENCH_DIR / "gsm8k_test_1319.json",
    ]:
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            if len(data) == 1319:
                print(f"  [Data] Loaded GSM8K full 1,319 from {cand}", flush=True)
                return data
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [{"question": r["question"], "answer": r["answer"]} for r in ds]
    assert len(items) == 1319, f"Expected 1319 GSM8K test items, got {len(items)}"
    print(f"  [Data] Loaded GSM8K full {len(items)} from HF openai/gsm8k", flush=True)
    return items


def load_tydiqa_arabic_full() -> List[Dict]:
    from datasets import load_dataset

    val_ds = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="validation")
    items: List[Dict] = []
    for row in val_ds:
        if row["id"].split("-")[0] == "arabic":
            golds = [a for a in row["answers"]["text"] if a and a.strip()]
            if not golds:
                continue
            items.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "context": row["context"],
                    "question": row["question"],
                    "answers": golds,
                }
            )
    print(f"  [Data] Loaded TyDiQA-GoldP Arabic full validation: n={len(items)}", flush=True)
    return items


def load_hotpotqa_val(limit_n: int = 0) -> List[Dict]:
    from datasets import load_dataset

    split = f"validation[:{limit_n}]" if limit_n > 0 else "validation"
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    items = list(ds)
    print(f"  [Data] Loaded HotpotQA distractor validation: n={len(items)}", flush=True)
    return items


# =============================================================================
# Core Batched Greedy Generator (Exact Parity With Existing Suite)
# =============================================================================
@torch.no_grad()
def greedy_generate_ids(
    mod,
    enc_list: List[List[int]],
    eos_set: Set[int],
    pad_id: int,
    device: torch.device,
    ban_t: Optional[torch.Tensor],
    max_new_tokens: int,
    bs: int,
    stop_on_newline_after_content: bool = False,
    surf_map: Optional[Dict[int, str]] = None,
    log_every: int = 500,
    tag: str = "",
    max_prefill_tokens: int = 48000,
) -> List[List[int]]:
    all_g: List[List[int]] = []
    t0 = time.time()
    n_tot = len(enc_list)
    next_log = log_every
    supports_ltk = True
    idx = 0
    while idx < n_tot:
        # Dynamically cap micro-batch size when a prompt splits very long so prefill never OOMs.
        end = min(idx + bs, n_tot)
        ml = max(len(x) for x in enc_list[idx:end])
        if (end - idx) * ml > max_prefill_tokens and (end - idx) > 1:
            sub_bs = max(1, max_prefill_tokens // max(1, ml))
            end = min(idx + sub_bs, n_tot)
            ml = max(len(x) for x in enc_list[idx:end])
        ch = enc_list[idx:end]
        idx = end
        B = len(ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1

        if supports_ltk:
            try:
                op = mod(input_ids=inp, attention_mask=msk, use_cache=True, logits_to_keep=1)
            except TypeError:
                supports_ltk = False
                op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        else:
            op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = op.past_key_values
        lg = op.logits[:, -1, :].float()
        if ban_t is not None and len(ban_t) > 0:
            lg[:, ban_t] = -1e9
        nxt = lg.argmax(dim=-1)
        del op

        gs: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        has_content = [False] * B
        for stp in range(max_new_tokens):
            stoks = nxt.tolist()
            all_d = True
            for bi in range(B):
                if not done[bi]:
                    t = stoks[bi]
                    if t in eos_set:
                        done[bi] = True
                        if not stop_on_newline_after_content:
                            gs[bi].append(t)
                    else:
                        gs[bi].append(t)
                        if stop_on_newline_after_content and surf_map is not None:
                            s_t = surf_map.get(t, "")
                            if "\n" in s_t and has_content[bi]:
                                done[bi] = True
                            else:
                                if s_t.strip():
                                    has_content[bi] = True
                                all_d = False
                        else:
                            all_d = False
            if all_d or stp == max_new_tokens - 1:
                break
            msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
            past = op.past_key_values
            lg = op.logits[:, -1, :].float()
            if ban_t is not None and len(ban_t) > 0:
                lg[:, ban_t] = -1e9
            nxt = lg.argmax(dim=-1)
            del op
        all_g.extend(gs)
        del past, inp, msk, nxt, lg

        done_n = len(all_g)
        if log_every > 0 and done_n >= next_log and done_n < n_tot:
            el = time.time() - t0
            eta = el * (n_tot - done_n) / max(1, done_n)
            print(f"    [{tag}] {done_n}/{n_tot} ({el:.0f}s elapsed, ETA {eta:.0f}s)", flush=True)
            while next_log <= done_n:
                next_log += log_every
    return all_g


# =============================================================================
# Task Runners
# =============================================================================
def run_gsm8k_2x2_task(
    task_key: str,
    model_id: str,
    mod,
    tok,
    gsm_items: List[Dict],
    bs: int,
    max_new_tokens: int,
    device: torch.device,
    results: Dict,
    cache: Dict,
    out_json: Path,
    cache_json: Path,
    smoke: bool,
) -> None:
    if not smoke and results.get(task_key, {}).get("_done"):
        print(f"=== [SKIP] {task_key} already done ===", flush=True)
        return

    t0 = time.time()
    n = len(gsm_items)
    print(f"\n{'='*76}\nTASK: {task_key} | {model_id} | GSM8K n={n} | bs={bs} | max_tok={max_new_tokens}\n{'='*76}", flush=True)

    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    sd_b = get_single_digit_map(tok, Vb)

    md_ids = []
    for tid in range(Vlim):
        s = decode_piece_surface_fixed(tok, tid)
        if s and s.isascii() and s.strip().isdigit() and len(s.strip()) >= 2:
            md_ids.append(tid)
    md_t = torch.tensor(md_ids, dtype=torch.long, device=device)

    prompts = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_items]
    golds = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_items]

    enc_nat = [tok.encode(p, add_special_tokens=True) for p in prompts]
    has_bos = bool(
        enc_nat
        and enc_nat[0]
        and isinstance(tok.bos_token_id, int)
        and enc_nat[0][0] == tok.bos_token_id
    )
    enc_spl = []
    for p in prompts:
        ids_s = encode_native_split_digits(tok, sd_b, p)
        if has_bos and (not ids_s or ids_s[0] != tok.bos_token_id):
            ids_s = [tok.bos_token_id] + ids_s
        enc_spl.append(ids_s)

    task_cache = cache.setdefault(task_key, {})
    arms_out: Dict = {}
    hits_by_arm: Dict[str, List[int]] = {}

    arm_specs = [
        ("native", enc_nat, None),
        ("input_split", enc_spl, None),
        ("output_split", enc_nat, md_t),
        ("both_split", enc_spl, md_t),
    ]

    for aname, ein, bt in arm_specs:
        if not smoke and aname in task_cache and len(task_cache[aname]["hits"]) == n:
            rec = task_cache[aname]
            hits_by_arm[aname] = rec["hits"]
            arms_out[aname] = rec["summary"]
            print(f"  [Resume {task_key} | {aname:12s}] Acc={rec['summary']['acc_pct']:5.2f}%", flush=True)
            continue

        ta = time.time()
        all_g = greedy_generate_ids(
            mod,
            ein,
            eos_set,
            pad_id,
            device,
            ban_t=bt,
            max_new_tokens=max_new_tokens,
            bs=bs,
            log_every=300,
            tag=f"{task_key}:{aname}",
        )
        hits: List[int] = []
        strict_hits: List[int] = []
        for g_ids, gold in zip(all_g, golds):
            txt = tok.decode(g_ids, skip_special_tokens=True)
            pred = extract_pred_num(txt)
            ok = int(bool(pred) and norm_num(pred) == gold)
            hits.append(ok)
            strict_hits.append(int(ok and ("####" in txt)))

        summ = {
            "n": n,
            "acc_pct": round(float(np.mean(hits) * 100.0), 2),
            "strict_hash_pct": round(float(np.mean(strict_hits) * 100.0), 2),
            "slice_bias_250": slice_bias_check(hits, 250),
            "elapsed_sec": round(time.time() - ta, 1),
        }
        hits_by_arm[aname] = hits
        arms_out[aname] = summ
        print(
            f"  [{task_key} | {aname:12s}] Acc={summ['acc_pct']:5.2f}% Strict={summ['strict_hash_pct']:5.2f}% "
            f"(p250={summ['slice_bias_250'].get('prefix_pct')}% rem={summ['slice_bias_250'].get('remainder_pct')}%) "
            f"in {summ['elapsed_sec']:.1f}s",
            flush=True,
        )
        if not smoke:
            task_cache[aname] = {"summary": summ, "hits": hits}
            save_json_atomic(cache, cache_json)

    mc = {
        "nat_vs_out": paired_mcnemar_exact(hits_by_arm["native"], hits_by_arm["output_split"]),
        "in_vs_out": paired_mcnemar_exact(hits_by_arm["input_split"], hits_by_arm["output_split"]),
        "nat_vs_in": paired_mcnemar_exact(hits_by_arm["native"], hits_by_arm["input_split"]),
        "out_vs_both": paired_mcnemar_exact(hits_by_arm["output_split"], hits_by_arm["both_split"]),
    }
    print(
        f"  [{task_key} SUMMARY] Nat={arms_out['native']['acc_pct']:.1f}% | In={arms_out['input_split']['acc_pct']:.1f}% | "
        f"Out={arms_out['output_split']['acc_pct']:.1f}% | Both={arms_out['both_split']['acc_pct']:.1f}% | "
        f"Out-Nat={-mc['nat_vs_out']['diff_pp']:+.1f}pp (W-L={mc['nat_vs_out']['wins']}-{mc['nat_vs_out']['losses']}, p={mc['nat_vs_out']['mcnemar_p']:.2e})",
        flush=True,
    )

    results[task_key] = {
        "model": model_id,
        "benchmark": "GSM8K_full_test",
        "n": n,
        "bs": bs,
        "max_new_tokens": max_new_tokens,
        "n_banned_multidigit": len(md_ids),
        "arms": arms_out,
        "mcnemar": mc,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    }
    if not smoke:
        save_json_atomic(results, out_json)


def run_tydiqa_ar_full_task(
    mod,
    tok,
    mistral_surfs: Set[str],
    items: List[Dict],
    bs: int,
    device: torch.device,
    results: Dict,
    cache: Dict,
    out_json: Path,
    cache_json: Path,
    smoke: bool,
) -> None:
    task_key = "llama31_tydiqa_ar"
    if not smoke and results.get(task_key, {}).get("_done"):
        print(f"=== [SKIP] {task_key} already done ===", flush=True)
        return

    t0 = time.time()
    n = len(items)
    print(f"\n{'='*76}\nTASK: {task_key} | Llama-3.1-8B | TyDiQA-GoldP Arabic FULL dev n={n} | bs={bs}\n{'='*76}", flush=True)

    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

    # Exact build_real_donor_mask for Arabic (>=2 Arabic chars absent from Mistral-32k)
    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
    masked_ids: Set[int] = set()
    all_multi_native = 0
    for tid, s in surf_map.items():
        if not s:
            continue
        sc = sum(1 for ch in s if is_arabic_ch(ch))
        if sc >= 2:
            all_multi_native += 1
            if s not in mistral_surfs:
                masked_ids.add(tid)

    # Exact fallback splitter preserving all unmasked char/byte tokens
    byte_tok_map: Dict[bytes, int] = {}
    for tid in range(len(tok)):
        if tid in masked_ids:
            continue
        s = decode_piece_surface_fixed(tok, tid)
        if s and len(s.encode("utf-8")) == 1:
            b = s.encode("utf-8")
            if b not in byte_tok_map:
                byte_tok_map[b] = tid

    split_cache: Dict[int, List[int]] = {}

    def split_tid(tid: int) -> List[int]:
        if tid not in masked_ids:
            return [tid]
        if tid in split_cache:
            return split_cache[tid]
        surf = surf_map.get(tid, "")
        if not surf:
            split_cache[tid] = [tid]
            return [tid]
        out: List[int] = []
        for ch in surf:
            c_ids = tok.encode(ch, add_special_tokens=False)
            if c_ids and all(x not in masked_ids for x in c_ids):
                out.extend(c_ids)
            else:
                raw_b = ch.encode("utf-8")
                b_ids = [byte_tok_map[raw_b[bi : bi + 1]] for bi in range(len(raw_b)) if raw_b[bi : bi + 1] in byte_tok_map]
                if len(b_ids) == len(raw_b):
                    out.extend(b_ids)
                else:
                    out.extend(c_ids if c_ids else [tid])
        split_cache[tid] = out if out else [tid]
        return split_cache[tid]

    enc_nat: List[List[int]] = []
    for it in items:
        ctx = it["context"][:1800]
        user_msg = (
            f"Passage:\n{ctx}\n\n"
            f"Question: {it['question']}\n\n"
            f"Extract the exact short answer span directly from the passage in the same language as the question. "
            f"Output ONLY the answer span with no explanation."
        )
        txt = tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
        enc_nat.append(tok.encode(txt, add_special_tokens=False))
    enc_spl = [[t for tid in seq for t in split_tid(tid)] for seq in enc_nat]

    ban_t = torch.tensor(sorted(masked_ids), dtype=torch.long, device=device)

    task_cache = cache.setdefault(task_key, {})
    arms_out: Dict = {}
    em_by_arm: Dict[str, List[int]] = {}
    cf1_by_arm: Dict[str, List[float]] = {}

    for aname, ein, bt in [
        ("native", enc_nat, None),
        ("input_split", enc_spl, None),
        ("output_split", enc_nat, ban_t),
        ("both_split", enc_spl, ban_t),
    ]:
        if not smoke and aname in task_cache and len(task_cache[aname]["em_hits"]) == n:
            rec = task_cache[aname]
            em_by_arm[aname] = rec["em_hits"]
            cf1_by_arm[aname] = rec["cf1s"]
            arms_out[aname] = rec["summary"]
            print(f"  [Resume {task_key} | {aname:12s}] EM={rec['summary']['em_pct']:5.2f}% CF1={rec['summary']['char_f1_pct']:5.2f}%", flush=True)
            continue

        ta = time.time()
        all_g = greedy_generate_ids(
            mod, ein, eos_set, pad_id, device, ban_t=bt, max_new_tokens=48, bs=bs, log_every=300, tag=f"{task_key}:{aname}"
        )
        preds = [tok.decode(g, skip_special_tokens=True) for g in all_g]
        scores = [score_tydiqa_item(p, it["answers"]) for p, it in zip(preds, items)]
        em_hits = [int(s["em"] >= 0.5) for s in scores]
        cf1s = [float(s["char_f1"]) for s in scores]
        summ = {
            "n": n,
            "em_pct": round(100.0 * float(np.mean([s["em"] for s in scores])), 2),
            "tok_f1_pct": round(100.0 * float(np.mean([s["tok_f1"] for s in scores])), 2),
            "char_f1_pct": round(100.0 * float(np.mean(cf1s)), 2),
            "truncated_pct": round(100.0 * float(np.mean([s["truncated"] for s in scores])), 2),
            "empty_pct": round(100.0 * float(np.mean([s["empty"] for s in scores])), 2),
            "slice_bias_250_em": slice_bias_check(em_hits, 250),
            "elapsed_sec": round(time.time() - ta, 1),
        }
        em_by_arm[aname] = em_hits
        cf1_by_arm[aname] = cf1s
        arms_out[aname] = summ
        print(
            f"  [{task_key} | {aname:12s}] EM={summ['em_pct']:5.2f}% CF1={summ['char_f1_pct']:5.2f}% "
            f"Trunc={summ['truncated_pct']:4.1f}% (p250={summ['slice_bias_250_em'].get('prefix_pct')}% rem={summ['slice_bias_250_em'].get('remainder_pct')}%) "
            f"in {summ['elapsed_sec']:.1f}s",
            flush=True,
        )
        if not smoke:
            task_cache[aname] = {"summary": summ, "em_hits": em_hits, "cf1s": cf1s}
            save_json_atomic(cache, cache_json)

    mc_em = {
        "nat_vs_out": paired_mcnemar_exact(em_by_arm["native"], em_by_arm["output_split"]),
        "in_vs_out": paired_mcnemar_exact(em_by_arm["input_split"], em_by_arm["output_split"]),
        "nat_vs_in": paired_mcnemar_exact(em_by_arm["native"], em_by_arm["input_split"]),
    }
    boot_cf1 = {
        "nat_vs_out": paired_boot_mean_ci(cf1_by_arm["native"], cf1_by_arm["output_split"]),
        "in_vs_out": paired_boot_mean_ci(cf1_by_arm["input_split"], cf1_by_arm["output_split"]),
    }
    print(
        f"  [{task_key} SUMMARY] EM: Nat={arms_out['native']['em_pct']:.1f}% In={arms_out['input_split']['em_pct']:.1f}% "
        f"Out={arms_out['output_split']['em_pct']:.1f}% (Out-Nat={-mc_em['nat_vs_out']['diff_pp']:+.1f}pp, p={mc_em['nat_vs_out']['mcnemar_p']:.2e}) | "
        f"CF1: Nat={arms_out['native']['char_f1_pct']:.1f}% In={arms_out['input_split']['char_f1_pct']:.1f}% Out={arms_out['output_split']['char_f1_pct']:.1f}%",
        flush=True,
    )

    results[task_key] = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "benchmark": "TyDiQA-GoldP_Arabic_full_val",
        "n": n,
        "bs": bs,
        "max_new_tokens": 48,
        "mask_stats": {
            "n_native_multi_arabic": all_multi_native,
            "n_masked_missing_in_mistral32k": len(masked_ids),
            "pct_native_multi_masked": round(100.0 * len(masked_ids) / max(1, all_multi_native), 2),
        },
        "arms": arms_out,
        "mcnemar_em": mc_em,
        "boot_cf1": boot_cf1,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    }
    if not smoke:
        save_json_atomic(results, out_json)


def run_hotpotqa_full_task(
    mod,
    tok,
    mistral_surfs: Set[str],
    items: List[Dict],
    bs: int,
    device: torch.device,
    results: Dict,
    cache: Dict,
    out_json: Path,
    cache_json: Path,
    smoke: bool,
) -> None:
    task_key = "llama31_hotpotqa"
    if not smoke and results.get(task_key, {}).get("_done") and results.get(task_key, {}).get("n") == len(items):
        print(f"=== [SKIP] {task_key} (n={len(items)}) already done ===", flush=True)
        return

    t0 = time.time()
    n = len(items)
    print(f"\n{'='*76}\nTASK: {task_key} | Llama-3.1-8B | HotpotQA distractor val n={n} | bs={bs}\n{'='*76}", flush=True)

    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
    special_ids = set(tok.all_special_ids)

    # Exact real Mistral-32k mask matching hotpot_chat_masking.py
    ban_real_mistral: Set[int] = set()
    for tid, s in surf_map.items():
        if tid in special_ids or not s or "\ufffd" in s or not s.isascii():
            continue
        core = s[1:] if s.startswith(" ") else s
        if len(core) >= 2 and core.isalpha() and (s not in mistral_surfs):
            ban_real_mistral.add(tid)

    ret_map: Dict[str, int] = {}
    for tid, s in surf_map.items():
        if tid in special_ids or tid in ban_real_mistral or not s or "\ufffd" in s or len(s) > 4:
            continue
        if s not in ret_map:
            ret_map[s] = tid

    def _fb_char(ch: str) -> List[int]:
        if ch in ret_map:
            return [ret_map[ch]]
        return tok.encode(ch, add_special_tokens=False)

    golds: List[str] = []
    idx_len5_entity: List[int] = []
    enc_nat: List[List[int]] = []
    for i, it in enumerate(items):
        ctx = build_hotpot_gold_context(it)
        q = it["question"].strip()
        a = it["answer"].strip()
        golds.append(a)
        msg = (
            "Read the passages and answer the question with ONLY the exact short answer "
            "(a name, phrase, year, yes, or no). Do not include any explanation or extra words.\n\n"
            f"Passages:\n{ctx}\n\n"
            f"Question: {q}"
        )
        rendered = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        enc_nat.append(tok.encode(rendered, add_special_tokens=False))
        is_yn = a.lower() in ("yes", "no")
        has_dig = any(ch.isdigit() for ch in a)
        if not is_yn and not has_dig and any(len(w) >= 5 and w.isalpha() for w in re.findall(r"[A-Za-z]+", a)):
            idx_len5_entity.append(i)

    # Pre-cache split per banned token ID so splitting 7,405 prompts takes <1 second
    tid_split_cache: Dict[int, List[int]] = {
        tid: split_surface_greedy_retained(surf_map[tid], ret_map, _fb_char, max_piece_len=4)
        for tid in ban_real_mistral
    }
    enc_spl: List[List[int]] = []
    for seq in enc_nat:
        ns: List[int] = []
        for tid in seq:
            if tid not in special_ids and tid in tid_split_cache:
                ns.extend(tid_split_cache[tid])
            else:
                ns.append(tid)
        enc_spl.append(ns)

    ban_t = torch.tensor(sorted(ban_real_mistral), dtype=torch.long, device=device)

    task_cache = cache.setdefault(f"{task_key}_n{n}", {})
    arms_out: Dict = {}
    em_by_arm: Dict[str, List[int]] = {}
    f1_by_arm: Dict[str, List[float]] = {}

    for aname, ein, bt in [
        ("native", enc_nat, None),
        ("input_split", enc_spl, None),
        ("output_split", enc_nat, ban_t),
        ("both_split", enc_spl, ban_t),
    ]:
        if not smoke and aname in task_cache and len(task_cache[aname]["em_hits"]) == n:
            rec = task_cache[aname]
            em_by_arm[aname] = rec["em_hits"]
            f1_by_arm[aname] = rec["f1s"]
            arms_out[aname] = rec["summary"]
            print(f"  [Resume {task_key} | {aname:12s}] EM={rec['summary']['all_em_pct']:5.2f}%", flush=True)
            continue

        ta = time.time()
        all_g = greedy_generate_ids(
            mod,
            ein,
            eos_set,
            pad_id,
            device,
            ban_t=bt,
            max_new_tokens=32,
            bs=bs,
            stop_on_newline_after_content=True,
            surf_map=surf_map,
            log_every=1000,
            tag=f"{task_key}:{aname}",
        )
        preds = [extract_hotpot_first_line(tok.decode(g, skip_special_tokens=True)) for g in all_g]
        em_hits, tf1s, cf1s, conts, truncs = [], [], [], [], []
        for pr, gd in zip(preds, golds):
            em, tf1, cf1, cont = compute_squad_em_f1(pr, gd)
            em_hits.append(int(em))
            tf1s.append(float(tf1))
            cf1s.append(float(cf1))
            conts.append(int(cont))
            truncs.append(int(detect_mid_word_truncation_en(pr, gd, min_word_len=5)))

        ent_em = [em_hits[i] for i in idx_len5_entity]
        ent_tr = [truncs[i] for i in idx_len5_entity]
        summ = {
            "n": n,
            "all_em_pct": round(100.0 * float(np.mean(em_hits)), 2),
            "all_token_f1_pct": round(100.0 * float(np.mean(tf1s)), 2),
            "all_char_f1_pct": round(100.0 * float(np.mean(cf1s)), 2),
            "all_contains_pct": round(100.0 * float(np.mean(conts)), 2),
            "all_midword_trunc_pct": round(100.0 * float(np.mean(truncs)), 2),
            "n_len5_entity": len(idx_len5_entity),
            "ent_em_pct": round(100.0 * float(np.mean(ent_em)), 2) if ent_em else 0.0,
            "ent_midword_trunc_pct": round(100.0 * float(np.mean(ent_tr)), 2) if ent_tr else 0.0,
            "slice_bias_150": slice_bias_check(em_hits, 150),
            "slice_bias_500": slice_bias_check(em_hits, 500),
            "elapsed_sec": round(time.time() - ta, 1),
        }
        em_by_arm[aname] = em_hits
        f1_by_arm[aname] = tf1s
        arms_out[aname] = summ
        print(
            f"  [{task_key} | {aname:12s}] EM={summ['all_em_pct']:5.2f}% F1={summ['all_token_f1_pct']:5.2f}% "
            f"EntEM={summ['ent_em_pct']:5.2f}% Trunc={summ['ent_midword_trunc_pct']:4.1f}% "
            f"(p150={summ['slice_bias_150'].get('prefix_pct')}% p500={summ['slice_bias_500'].get('prefix_pct')}%) "
            f"in {summ['elapsed_sec']:.1f}s",
            flush=True,
        )
        if not smoke:
            task_cache[aname] = {"summary": summ, "em_hits": em_hits, "f1s": tf1s}
            save_json_atomic(cache, cache_json)

    mc_em = {
        "nat_vs_out": paired_mcnemar_exact(em_by_arm["native"], em_by_arm["output_split"]),
        "in_vs_out": paired_mcnemar_exact(em_by_arm["input_split"], em_by_arm["output_split"]),
        "nat_vs_in": paired_mcnemar_exact(em_by_arm["native"], em_by_arm["input_split"]),
        "out_vs_both": paired_mcnemar_exact(em_by_arm["output_split"], em_by_arm["both_split"]),
    }
    mc_500 = {}
    if n >= 500:
        mc_500 = {
            "nat_vs_out_500": paired_mcnemar_exact(em_by_arm["native"][:500], em_by_arm["output_split"][:500]),
            "in_vs_out_500": paired_mcnemar_exact(em_by_arm["input_split"][:500], em_by_arm["output_split"][:500]),
        }
    print(
        f"  [{task_key} SUMMARY n={n}] Nat={arms_out['native']['all_em_pct']:.1f}% | In={arms_out['input_split']['all_em_pct']:.1f}% | "
        f"Out={arms_out['output_split']['all_em_pct']:.1f}% | Both={arms_out['both_split']['all_em_pct']:.1f}% | "
        f"Out-Nat={-mc_em['nat_vs_out']['diff_pp']:+.1f}pp (W-L={mc_em['nat_vs_out']['wins']}-{mc_em['nat_vs_out']['losses']}, p={mc_em['nat_vs_out']['mcnemar_p']:.2e})",
        flush=True,
    )

    results[task_key] = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "benchmark": f"HotpotQA_distractor_val_n{n}",
        "n": n,
        "bs": bs,
        "max_new_tokens": 32,
        "n_banned_mistral": len(ban_real_mistral),
        "arms": arms_out,
        "mcnemar_em": mc_em,
        "mcnemar_em_first500": mc_500,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    }
    if not smoke:
        save_json_atomic(results, out_json)


def print_table1a_preview(results: Dict) -> None:
    print("\n" + "=" * 84)
    print("TABLE 1 PANEL A — FULL-BENCHMARK SUMMARY (READY FOR LATEX)")
    print("=" * 84)
    rows = [
        ("llama31_gsm8k", "Llama-3.1-8B (GSM8K)", "acc_pct"),
        ("olmo2_gsm8k", "OLMo-2-7B (GSM8K)", "acc_pct"),
        ("phi4_gsm8k", "Phi-4-14B (GSM8K)", "acc_pct"),
        ("llama31_hotpotqa", "Llama-3.1-8B (HotpotQA)", "all_em_pct"),
        ("llama31_tydiqa_ar", "Llama-3.1-8B (TyDiQA-Ar)", "em_pct"),
    ]
    for key, label, mkey in rows:
        if key not in results:
            continue
        r = results[key]
        arms = r["arms"]
        nat = arms["native"][mkey]
        inp = arms["input_split"][mkey]
        out = arms["output_split"][mkey]
        drop = out - nat
        print(f"  {label:28s} (n={r['n']:5d}): Native={nat:5.1f} | In={inp:5.1f} | Out={out:5.1f} | Drop={drop:+6.1f}")
    print("=" * 84 + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-Benchmark Table 1 Panel A Verification")
    ap.add_argument("--smoke", action="store_true", help="Fast n=8 smoke test across selected tasks")
    ap.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks or 'all'")
    ap.add_argument("--hotpot-n", type=int, default=0, help="HotpotQA item count (0 = FULL 7,405 val)")
    ap.add_argument("--bs-gsm8k", type=int, default=64, help="Batch size for 7B/8B GSM8K (default 64)")
    ap.add_argument("--bs-14b", type=int, default=64, help="Batch size for Phi-4-14B GSM8K (default 64; 32 on 48GB)")
    ap.add_argument("--bs-qa", type=int, default=64, help="Batch size for TyDiQA/HotpotQA (default 64)")
    ap.add_argument("--max-gsm-tok", type=int, default=384, help="Max new tokens for GSM8K (default 384)")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    selected = ALL_TASKS if args.tasks.strip().lower() == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in ALL_TASKS]
    assert not unknown, f"Unknown tasks: {unknown}. Valid: {ALL_TASKS}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "table1_fullsets_verification_results.json"
    cache_json = out_dir / "table1_fullsets_verification_hits_cache.json"

    results = {} if args.smoke else load_json_if_exists(out_json)
    cache = {} if args.smoke else load_json_if_exists(cache_json)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t_start = time.time()
    print(f"[Table1-FullSets] device={device} dtype={dtype} tasks={selected} smoke={args.smoke}", flush=True)

    # Pre-load Mistral-32k tokenizer surface set once if needed (tokenizer only, ~1MB, no weights!)
    mistral_surfs: Optional[Set[str]] = None
    if any(t in selected for t in ("llama31_tydiqa_ar", "llama31_hotpotqa")):
        mtok = load_tokenizer_robust("mistralai/Mistral-7B-Instruct-v0.3")
        mistral_surfs = set()
        for tid in range(len(mtok)):
            s = decode_piece_surface_fixed(mtok, tid)
            if s and "\ufffd" not in s:
                mistral_surfs.add(s)
        print(f"  [Mistral-32k] Loaded {len(mistral_surfs)} surface strings (tokenizer only)", flush=True)
        del mtok

    gsm_items: Optional[List[Dict]] = None
    if any(t in selected for t in ("llama31_gsm8k", "olmo2_gsm8k", "phi4_gsm8k")):
        gsm_items = load_gsm8k_full()
        if args.smoke:
            gsm_items = gsm_items[:8]

    # -------------------------------------------------------------------------
    # Block 1: Load Llama-3.1-8B ONCE for TyDiQA-Ar, GSM8K-1319, and HotpotQA
    # -------------------------------------------------------------------------
    llama_tasks = [t for t in ("llama31_tydiqa_ar", "llama31_gsm8k", "llama31_hotpotqa") if t in selected]
    def _task_needs_run(tkey: str) -> bool:
        if args.smoke:
            return True
        rec = results.get(tkey, {})
        if not rec.get("_done"):
            return True
        if tkey == "llama31_hotpotqa":
            expected_n = args.hotpot_n if args.hotpot_n > 0 else 7405
            return rec.get("n", 0) != expected_n
        return False

    need_llama = any(_task_needs_run(t) for t in llama_tasks)
    if llama_tasks and need_llama:
        l_tok = load_tokenizer_robust("meta-llama/Llama-3.1-8B-Instruct")
        l_mod = load_model_robust("meta-llama/Llama-3.1-8B-Instruct", dtype, device)
        if "llama31_tydiqa_ar" in llama_tasks:
            tydi_items = load_tydiqa_arabic_full()
            if args.smoke:
                tydi_items = tydi_items[:8]
            run_tydiqa_ar_full_task(
                l_mod, l_tok, mistral_surfs, tydi_items,
                bs=min(8, args.bs_qa) if args.smoke else args.bs_qa,
                device=device, results=results, cache=cache, out_json=out_json, cache_json=cache_json, smoke=args.smoke,
            )
        if "llama31_gsm8k" in llama_tasks:
            run_gsm8k_2x2_task(
                "llama31_gsm8k", "meta-llama/Llama-3.1-8B-Instruct", l_mod, l_tok, gsm_items,
                bs=min(8, args.bs_gsm8k) if args.smoke else args.bs_gsm8k,
                max_new_tokens=args.max_gsm_tok, device=device, results=results, cache=cache,
                out_json=out_json, cache_json=cache_json, smoke=args.smoke,
            )
        if "llama31_hotpotqa" in llama_tasks:
            hp_n = 8 if args.smoke else args.hotpot_n
            hp_items = load_hotpotqa_val(limit_n=hp_n)
            run_hotpotqa_full_task(
                l_mod, l_tok, mistral_surfs, hp_items,
                bs=min(8, args.bs_qa) if args.smoke else args.bs_qa,
                device=device, results=results, cache=cache, out_json=out_json, cache_json=cache_json, smoke=args.smoke,
            )
        del l_mod, l_tok
        clear_mem()

    # -------------------------------------------------------------------------
    # Block 2: OLMo-2-7B GSM8K Full 1,319
    # -------------------------------------------------------------------------
    if "olmo2_gsm8k" in selected and (args.smoke or not results.get("olmo2_gsm8k", {}).get("_done")):
        o_tok = load_tokenizer_robust("allenai/OLMo-2-1124-7B-Instruct")
        o_mod = load_model_robust("allenai/OLMo-2-1124-7B-Instruct", dtype, device)
        run_gsm8k_2x2_task(
            "olmo2_gsm8k", "allenai/OLMo-2-1124-7B-Instruct", o_mod, o_tok, gsm_items,
            bs=min(8, args.bs_gsm8k) if args.smoke else args.bs_gsm8k,
            max_new_tokens=args.max_gsm_tok, device=device, results=results, cache=cache,
            out_json=out_json, cache_json=cache_json, smoke=args.smoke,
        )
        del o_mod, o_tok
        clear_mem()

    # -------------------------------------------------------------------------
    # Block 3: Phi-4-14B GSM8K Full 1,319
    # -------------------------------------------------------------------------
    if "phi4_gsm8k" in selected and (args.smoke or not results.get("phi4_gsm8k", {}).get("_done")):
        p_tok = load_tokenizer_robust("microsoft/phi-4")
        p_mod = load_model_robust("microsoft/phi-4", dtype, device)
        run_gsm8k_2x2_task(
            "phi4_gsm8k", "microsoft/phi-4", p_mod, p_tok, gsm_items,
            bs=min(8, args.bs_14b) if args.smoke else args.bs_14b,
            max_new_tokens=args.max_gsm_tok, device=device, results=results, cache=cache,
            out_json=out_json, cache_json=cache_json, smoke=args.smoke,
        )
        del p_mod, p_tok
        clear_mem()

    print_table1a_preview(results)
    print(f"[Table1-FullSets] ALL DONE in {(time.time() - t_start)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
