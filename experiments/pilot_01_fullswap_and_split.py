#!/usr/bin/env python3
"""Pilot 01: End-to-End Cloud GPU Validation of LOOP-Align (1x 96GB RTX PRO 6000 / H800).

Three flagship zero-oracle pilot modes directly grounded in Paper #1:
  1. z31c_break_wall (Llama-3.2-3B-Instruct, matched to Paper #1 Table 13C Row 10):
       Wipes ALL 1,100 2-3 digit numeric rows in BOTH E_in and W_U (zero-oracle
       assertion; Paper #1 5M full-swap CPT plateaued at 10.4-12.0%).
       Compares under 100% FROZEN backbone + FP32 master weights on the exact
       decontaminated mixed corpus (with 200 3-digit numbers held out 100% unseen):
         - full:           OrderSensitiveComposer (f_phi, g_psi) + norm trust region
         - unordered:      UnorderedComposer ablation (tests collision breaking)
         - per_row_frozen: Direct per-row FP32 training (tests amortization / 0-shot)
  2. coarser_fullswap (Qwen2.5-7B-Instruct -> Llama-3.1Tok):
       True cross-tokenizer full E_in + W_U swap (152k -> 128k; base has NO
       multi-digit tokens at all). Tests Stage-1 frozen-backbone feedback KL +
       exact-Z chain-rule W_U calibration + first-piece upper-bound negative
       suppression across ablations: full | unordered | no_neg_bound.
  3. finer_split (Llama-3.1-8B-Instruct -> Qwen2.5Tok):
       True finer-donor transplant (frozen strict donor collapses GSM8K to ~6%).
       Head-to-head Stage-2 comparison updating ONLY top-2 layers + embeddings
       (zero vocab expansion, 0% inference overhead):
         - prefix_kl: LOOP-Align byte-prefix conditional posterior KL + anchor KL
         - ce:        Standard hard next-token CE on split donor text (same budget)

All runs use offline cached models/datasets, deterministic greedy evaluation,
and save per-item hits for exact paired McNemar & 10k bootstrap CI analysis.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Optionally enable local Hugging Face cache when HF_HOME is configured
if Path(os.environ.get("HF_HOME", "")).exists():
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", ""))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loop_align import (
    ByteAlignmentResult,
    InterfaceConfig,
    LoopAlignConfig,
    LoopAlignTrainer,
    OrderSensitiveComposer,
    PrefixTrieTeacher,
    UnorderedComposer,
    align_base_and_donor_tokens,
    build_digit_orthonormal_basis,
    build_token_byte_table,
    compute_subspace_energy,
)
from loop_align.composer import pack_subtoken_table

GSM_PROMPT_FMT = "Question: {q}\nLet's solve this step by step and end with '#### <number>'.\nSolution:"


def extract_gsm8k_gold(ans: str) -> str:
    m = re.search(r"####\s*([^\n]+)", ans)
    return m.group(1).strip() if m else ans.strip()


def norm_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return s.lower()
    v = m[-1]
    if "." in v:
        v = v.rstrip("0").rstrip(".")
    return v


def extract_pred_num(text: str) -> Tuple[str, bool]:
    m = re.search(r"####\s*([^\n]+)", text)
    if m:
        return norm_num(m.group(1)), True
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return (norm_num(nums[-1]), False) if nums else ("", False)


def resolve_hf_model(model_id: str) -> str:
    """Resolve local cached model directory when LOCAL_MODEL_CACHE_DIR is set, else HF Hub ID."""
    cache_roots = [
        os.environ.get("HF_LOCAL_MODELS_DIR", ""),
        os.environ.get("LOCAL_MODEL_CACHE_DIR", ""),
    ]
    short = model_id.split("/")[-1]
    for root in cache_roots:
        if not root:
            continue
        for cand in [
            Path(root) / short,
            Path(root) / model_id,
            Path(root) / model_id.replace("/", "--"),
        ]:
            if cand.exists():
                return str(cand)
    return model_id


def load_gsm8k_eval(n_items: int) -> List[Dict]:
    local_bench = Path(os.environ.get("LOCAL_BENCH_DIR", "data/benchmarks")) / "gsm8k_test_1319.json"
    if local_bench.exists():
        items = json.loads(local_bench.read_text(encoding="utf-8"))
        return items if (n_items <= 0 or n_items >= len(items)) else items[:n_items]
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    lim = len(ds) if (n_items <= 0 or n_items >= len(ds)) else n_items
    return [dict(ds[i]) for i in range(lim)]


def load_multilingual_corpus(
    corpus_mode: str,
    n_docs: int,
    seed: int = 2028,
    math_ratio: float = 0.65,
    exclude_substrings: Optional[Sequence[str]] = None,
) -> List[str]:
    """Load English or balanced decontaminated multilingual calibration corpora."""
    if corpus_mode == "english":
        return load_decontaminated_corpus(
            n_docs=n_docs, seed=seed, math_ratio=math_ratio, exclude_substrings=exclude_substrings
        )
    rng = random.Random(seed)
    cpt_dir = Path(os.environ.get("CPT_CORPUS_DIR", "data/cpt_corpus"))
    excl = [s for s in (exclude_substrings or []) if s]
    excl_re = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in excl) + r")\b") if excl else None

    def _read_jsonl_docs(fname: str, limit: int) -> List[str]:
        p = cpt_dir / fname
        if not p.exists():
            return []
        out_l: List[str] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                txt = str(json.loads(line).get("text", "")).strip()
                if len(txt) < 80:
                    continue
                if excl_re is not None and excl_re.search(txt) is not None:
                    continue
                out_l.append(txt[:2000])
                if len(out_l) >= limit * 2:
                    break
        rng.shuffle(out_l)
        return out_l[:limit]

    if corpus_mode == "multilingual_ar_zh_en":
        # Balanced 50% English+math (for MERGE) + 25% Chinese + 25% Arabic (for SPLIT)
        n_en = n_docs // 2
        n_zh = n_docs // 4
        n_ar = n_docs - n_en - n_zh
        en_docs = load_decontaminated_corpus(n_docs=n_en, seed=seed, math_ratio=math_ratio, exclude_substrings=exclude_substrings)
        zh_docs = _read_jsonl_docs("cal_zh_wiki.jsonl", n_zh)
        ar_docs = _read_jsonl_docs("cal_ar_disjoint.jsonl", n_ar)
        out = en_docs + zh_docs + ar_docs
        rng.shuffle(out)
        return out
    if corpus_mode == "cross_script_ar_th_en":
        # Balanced 40% math-free English prose + 30% Arabic + 30% Thai (0% math!)
        n_en = int(n_docs * 0.40)
        n_ar = int(n_docs * 0.30)
        n_th = n_docs - n_en - n_ar
        en_docs = load_decontaminated_corpus(n_docs=n_en, seed=seed, math_ratio=0.0, exclude_substrings=exclude_substrings)
        ar_docs = _read_jsonl_docs("cal_ar_disjoint.jsonl", n_ar)
        th_docs = _read_jsonl_docs("cal_th_wiki.jsonl", n_th)
        out = en_docs + ar_docs + th_docs
        rng.shuffle(out)
        return out
    raise ValueError(f"Unknown corpus_mode: {corpus_mode}")


def load_decontaminated_corpus(
    n_docs: int,
    seed: int = 2028,
    math_ratio: float = 0.65,
    exclude_substrings: Optional[Sequence[str]] = None,
) -> List[str]:
    """Load decontaminated calibration docs from CPT_CORPUS_DIR."""
    rng = random.Random(seed)
    excl = [s for s in (exclude_substrings or []) if s]
    excl_re = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in excl) + r")\b") if excl else None

    def _allowed(txt: str) -> bool:
        return excl_re is None or excl_re.search(txt) is None

    math_docs: List[str] = []
    web_docs: List[str] = []

    for cpath in [
        Path(os.environ.get("CPT_CORPUS_DIR", "data/cpt_corpus")) / "cpt_corpus_mixed_55m.jsonl",
        Path(os.environ.get("CPT_CORPUS_DIR", "data/cpt_corpus")) / "cpt_corpus_mixed.jsonl",
    ]:
        if cpath.exists():
            with cpath.open("r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    txt = str(obj.get("text", "")).strip()
                    if len(txt) < 80 or not _allowed(txt):
                        continue
                    src = str(obj.get("src", "")).lower()
                    if "math" in src or "gsm" in src or "Question:" in txt[:40]:
                        if len(math_docs) < n_docs * 2:
                            math_docs.append(txt[:2000])
                    else:
                        if len(web_docs) < n_docs * 2:
                            web_docs.append(txt[:2000])
                    if len(math_docs) >= n_docs * 2 and len(web_docs) >= n_docs * 2:
                        break
            break

    # Also pull GSM8K-train if math_docs is scarce
    if len(math_docs) < int(n_docs * math_ratio):
        try:
            from datasets import load_dataset

            ds_tr = load_dataset("openai/gsm8k", "main", split="train")
            for row in ds_tr:
                t = f"Question: {row['question']}\nSolution: {row['answer']}"
                if _allowed(t):
                    math_docs.append(t)
        except Exception as exc:
            print(f"[Warn] gsm8k train load skipped: {exc}", flush=True)

    rng.shuffle(math_docs)
    rng.shuffle(web_docs)
    n_math = min(len(math_docs), int(n_docs * math_ratio))
    n_web = min(len(web_docs), n_docs - n_math)
    out = math_docs[:n_math] + web_docs[:n_web]
    if len(out) < n_docs:
        rem = web_docs[n_web:] if math_ratio <= 0.0 else (math_docs[n_math:] + web_docs[n_web:])
        out.extend(rem[: n_docs - len(out)])
    rng.shuffle(out)
    return out[:n_docs]


def get_eos_ids(model, tokenizer) -> List[int]:
    ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            ids.add(tokenizer.eos_token_id)
        else:
            ids.update(int(x) for x in tokenizer.eos_token_id)
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
        e = gen_cfg.eos_token_id
        if isinstance(e, int):
            ids.add(e)
        else:
            ids.update(int(x) for x in e)
    V = model.get_output_embeddings().weight.shape[0]
    return sorted(x for x in ids if 0 <= x < V)


@torch.no_grad()
def evaluate_gsm8k(
    model,
    tokenizer,
    gsm_items: List[Dict],
    device: torch.device,
    tracked_token_set: Optional[set] = None,
    unseen_token_set: Optional[set] = None,
    max_new_tokens: int = 384,
    batch_size: int = 64,
    add_special_tokens: bool = True,
    prepend_bos_id: Optional[int] = None,
    override_eos_ids: Optional[List[int]] = None,
) -> Dict:
    """Fast deterministic greedy GSM8K evaluator saving per-item hits & emission stats."""
    model.eval()
    prompts = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_items]
    golds = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_items]

    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_ids = list(override_eos_ids) if override_eos_ids is not None else get_eos_ids(model, tokenizer)
    eos_set = set(eos_ids)

    # Length-sort GSM8K prompts for tighter batching, restoring exact original indices for paired McNemar!
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    hits: List[int] = [0] * len(prompts)
    strict_hits: List[int] = [0] * len(prompts)
    tot_gen_toks = 0
    tot_tracked_toks = 0
    tot_unseen_toks = 0
    exposed_items = 0
    unseen_exposed_items = 0
    unseen_exposed_hits = 0

    eff_bs = min(64, batch_size)
    gen_extra = {}
    try:
        if "logits_to_keep" in inspect.signature(model.forward).parameters:
            gen_extra["logits_to_keep"] = 1
    except Exception:
        pass
    for s in range(0, len(order), eff_bs):
        idxs = order[s : s + eff_bs]
        chunk = [prompts[i] for i in idxs]
        enc = tokenizer(
            chunk, return_tensors="pt", padding=True, add_special_tokens=add_special_tokens
        ).to(device)
        if prepend_bos_id is not None:
            b_sz = enc["input_ids"].shape[0]
            bos_col = torch.full((b_sz, 1), int(prepend_bos_id), dtype=torch.long, device=device)
            ones_col = torch.ones((b_sz, 1), dtype=enc["attention_mask"].dtype, device=device)
            enc["input_ids"] = torch.cat([bos_col, enc["input_ids"]], dim=1)
            enc["attention_mask"] = torch.cat([ones_col, enc["attention_mask"]], dim=1)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                **gen_extra,
            )
        gen_only = gen[:, in_len:].tolist()
        for orig_i, seq in zip(idxs, gen_only):
            # Truncate at first EOS
            for pos_i, tid in enumerate(seq):
                if tid in eos_set:
                    seq = seq[:pos_i]
                    break
            tot_gen_toks += len(seq)
            if tracked_token_set:
                n_tr = sum(1 for tid in seq if tid in tracked_token_set)
                tot_tracked_toks += n_tr
                if n_tr > 0:
                    exposed_items += 1
            n_un = 0
            if unseen_token_set:
                n_un = sum(1 for tid in seq if tid in unseen_token_set)
                tot_unseen_toks += n_un
                if n_un > 0:
                    unseen_exposed_items += 1

            txt = tokenizer.decode(seq, skip_special_tokens=True)
            pred, is_strict = extract_pred_num(txt)
            gold = golds[orig_i]
            ok = int(pred == gold and gold != "")
            hits[orig_i] = ok
            strict_hits[orig_i] = int(ok and is_strict)
            if n_un > 0 and ok:
                unseen_exposed_hits += 1

    tokenizer.padding_side = orig_pad_side
    n = max(1, len(hits))
    res = {
        "n": len(hits),
        "acc_pct": round(100.0 * sum(hits) / n, 2),
        "strict_hash_pct": round(100.0 * sum(strict_hits) / n, 2),
        "token_emission_pct": round(100.0 * tot_tracked_toks / max(1, tot_gen_toks), 3),
        "item_exposure_pct": round(100.0 * exposed_items / n, 2),
        "unseen_token_emitted": tot_unseen_toks,
        "unseen_exposed_items": unseen_exposed_items,
        "unseen_exposed_acc_pct": round(100.0 * unseen_exposed_hits / max(1, unseen_exposed_items), 2),
        "mean_gen_toks": round(tot_gen_toks / n, 1),
        "hits": hits,
    }
    return res


@torch.no_grad()
def evaluate_unseen_3digit_arith(
    model,
    tokenizer,
    heldout_3dig: List[str],
    device: torch.device,
    tracked_token_set: Optional[set] = None,
    batch_size: int = 64,
    add_special_tokens: bool = True,
    prepend_bos_id: Optional[int] = None,
    override_eos_ids: Optional[List[int]] = None,
) -> Dict:
    """Direct zero-shot probe on 200 HELD-OUT 3-digit numbers NEVER seen in calibration!

    Tests both: (1) reading a held-out 3-digit number (copy/add), and
    (2) emitting a held-out 3-digit number as the exact sum!
    """
    model.eval()
    rng = random.Random(2028)
    prompts: List[str] = []
    golds: List[str] = []
    for target_str in heldout_3dig[:200]:
        t = int(target_str)
        a = rng.randint(10, min(t - 10, 499))
        b = t - a
        prompts.append(f"Compute the exact sum. Output ONLY the integer.\n{a} + {b} =")
        golds.append(target_str)

    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_ids = list(override_eos_ids) if override_eos_ids is not None else get_eos_ids(model, tokenizer)
    eos_set = set(eos_ids)

    hits: List[int] = []
    emitted_tracked = 0
    for s in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[s : s + batch_size], return_tensors="pt", padding=True, add_special_tokens=add_special_tokens
        ).to(device)
        if prepend_bos_id is not None:
            b_sz = enc["input_ids"].shape[0]
            bos_col = torch.full((b_sz, 1), int(prepend_bos_id), dtype=torch.long, device=device)
            ones_col = torch.ones((b_sz, 1), dtype=enc["attention_mask"].dtype, device=device)
            enc["input_ids"] = torch.cat([bos_col, enc["input_ids"]], dim=1)
            enc["attention_mask"] = torch.cat([ones_col, enc["attention_mask"]], dim=1)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gen = model.generate(
                **enc,
                max_new_tokens=12,
                do_sample=False,
                eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        for idx, seq in enumerate(gen[:, in_len:].tolist()):
            for pos_i, tid in enumerate(seq):
                if tid in eos_set:
                    seq = seq[:pos_i]
                    break
            if tracked_token_set and any(t in tracked_token_set for t in seq):
                emitted_tracked += 1
            txt = tokenizer.decode(seq, skip_special_tokens=True).strip()
            nums = re.findall(r"\d+", txt)
            pred = nums[0] if nums else ""
            hits.append(int(pred == golds[s + idx]))

    tokenizer.padding_side = orig_pad_side
    n = max(1, len(hits))
    return {
        "n": len(hits),
        "unseen_3dig_acc_pct": round(100.0 * sum(hits) / n, 2),
        "unseen_3dig_emitted_pct": round(100.0 * emitted_tracked / n, 2),
        "hits": hits,
    }


def save_json_atomic(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# =============================================================================
# MODE 1: Z31C BREAK-THE-WALL PILOT (Llama-3.2-3B Full E_in + W_U Swap)
# Directly confronts Paper #1 Table 13C Row 10 (10.4-12.0% ceiling at 5M CPT!)
# =============================================================================
def run_z31c_break_wall(args, device: torch.device, results: Dict, out_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = resolve_hf_model(args.base_model or "meta-llama/Llama-3.2-3B-Instruct")
    print("=" * 80, flush=True)
    print(f"[Pilot 01 | z31c_break_wall] Model={model_id} | Ablation={args.ablation}", flush=True)
    print("=" * 80, flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)

    # Untie E_in and W_U cleanly
    E_orig = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    W_orig = mod.get_output_embeddings().weight.detach().float().cpu().clone()
    Vb, d_model = E_orig.shape
    Vlim = min(Vb, len(tok))

    # Build exact 1,100 2-3 digit ASCII numeric IDs (identical to Paper #1 Z31C!)
    tok_bytes = build_token_byte_table(tok, vocab_size=Vlim)
    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := tok_bytes[tid].decode("utf-8", errors="ignore")) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    num_set = set(num_ids)
    sd_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = build_digit_orthonormal_basis(E_orig[sd_ids]).to(device)

    # Hold out 200 3-digit numbers completely UNSEEN from training docs!
    rng_ho = random.Random(2028)
    heldout_3dig = sorted(rng_ho.sample([str(n) for n in range(100, 1000)], 200))
    heldout_set = set(heldout_3dig)
    unseen_num_ids = {tid for tid in num_ids if tok_bytes[tid].decode("ascii") in heldout_set}
    unseen_slots = [i for i, tid in enumerate(num_ids) if tid in unseen_num_ids]
    seen_slots = [i for i, tid in enumerate(num_ids) if tid not in unseen_num_ids]

    # Audit-only exact targets (STRICTLY NEVER USED IN TRAINING!)
    E_exact_audit = E_orig[num_ids].to(device)
    W_exact_audit = W_orig[num_ids].to(device)

    # Evaluate native baseline once (before wiping numeric rows!)
    gsm_items = load_gsm8k_eval(32 if args.smoke else args.eval_n)
    if "z31c_native_gsm8k" not in results:
        nat_gsm = evaluate_gsm8k(mod, tok, gsm_items, device, tracked_token_set=num_set, unseen_token_set=unseen_num_ids, batch_size=args.eval_bs)
        nat_3d = evaluate_unseen_3digit_arith(mod, tok, heldout_3dig, device, tracked_token_set=unseen_num_ids, batch_size=args.eval_bs)
        results["z31c_native_gsm8k"] = nat_gsm
        results["z31c_native_unseen3d"] = nat_3d
        save_json_atomic(out_path, results)
        print(f"  [Native Llama-3.2-3B] GSM8K={nat_gsm['acc_pct']}% (strict {nat_gsm['strict_hash_pct']}%, emit={nat_gsm['token_emission_pct']}%) | Unseen3D={nat_3d['unseen_3dig_acc_pct']}%", flush=True)

    # Now PHYSICALLY WIPE all 1,100 numeric rows in BOTH E_in and W_U (ZERO-ORACLE GUARANTEE!)
    in_emb = nn.Embedding(Vb, d_model, device=device, dtype=dtype)
    out_head = nn.Linear(d_model, Vb, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        in_emb.weight.copy_(E_orig.to(device=device, dtype=dtype))
        out_head.weight.copy_(W_orig.to(device=device, dtype=dtype))
        in_emb.weight[num_ids] = 0.0
        out_head.weight[num_ids] = 0.0
    mod.set_input_embeddings(in_emb)
    mod.set_output_embeddings(out_head)
    if hasattr(mod, "config") and hasattr(mod.config, "tie_word_embeddings"):
        mod.config.tie_word_embeddings = False

    # Freeze 100% of backbone weights (anti-compensation invariant!)
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)

    # Reference frozen base matrices (with num_ids ZEROED OUT!)
    E_base_f32 = in_emb.weight.detach().float().clone()
    W_base_f32 = out_head.weight.detach().float().clone()
    assert float(E_base_f32[num_ids].abs().max().item()) == 0.0, "Oracle leakage check failed!"
    assert float(W_base_f32[num_ids].abs().max().item()) == 0.0, "Oracle leakage check failed!"

    sh_ids = [tid for tid in range(Vlim) if tid not in num_set and tok_bytes[tid]]
    sh_t = torch.tensor(sh_ids[:8192], dtype=torch.long, device=device)
    med_ein_norm = float(E_base_f32[sh_t].norm(dim=-1).median().item())
    med_wu_norm = float(W_base_f32[sh_t].norm(dim=-1).median().item())

    # Sub-token decomposition of every 2-3 digit token into base single digits 0-9
    digit_sub_lists = [[sd_ids[int(ch)] for ch in tok_bytes[tid].decode("ascii")] for tid in num_ids]
    sub_ids, sub_lens = pack_subtoken_table(digit_sub_lists, max_subtokens=4, pad_id=0, device=device)
    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)

    # Build parameterization according to ablation arm
    if args.ablation == "per_row_frozen":
        # Direct per-row FP32 parameters initialized at norm-matched piece mean (NO amortization!)
        with torch.no_grad():
            sub_e = F.embedding(sub_ids, E_base_f32)
            sub_w = F.embedding(sub_ids, W_base_f32)
            pos_m = (torch.arange(sub_ids.shape[1], device=device).unsqueeze(0) < sub_lens.unsqueeze(1)).unsqueeze(-1).float()
            init_e = (sub_e * pos_m).sum(1) / sub_lens.unsqueeze(1).float()
            init_e = init_e * (med_ein_norm / init_e.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            init_w = (sub_w * pos_m).sum(1) / sub_lens.unsqueeze(1).float()
            init_w = init_w * (med_wu_norm / init_w.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        p_ein = nn.Parameter(init_e.clone())
        p_wu = nn.Parameter(init_w.clone())
        params = [p_ein, p_wu]
        f_ein, g_wu = None, None
    else:
        cls = UnorderedComposer if args.ablation == "unordered" else OrderSensitiveComposer
        ein_cfg = InterfaceConfig(
            d_model=d_model, d_hidden=args.d_hidden, n_heads=8, n_layers=2,
            max_subtokens=4, target_ref_norm=med_ein_norm, exact_norm_match=True,
        )
        wu_cfg = InterfaceConfig(
            d_model=d_model, d_hidden=args.d_hidden, n_heads=8, n_layers=2,
            max_subtokens=4, target_ref_norm=med_wu_norm, max_norm_mult=1.20, exact_norm_match=False,
        )
        f_ein = cls(ein_cfg).to(device)
        if args.tied_composer:
            g_wu = f_ein
            params = list(f_ein.parameters())
        else:
            g_wu = cls(wu_cfg).to(device)
            params = list(f_ein.parameters()) + list(g_wu.parameters())
        p_ein, p_wu = None, None

    def _current_rows() -> Tuple[torch.Tensor, torch.Tensor]:
        if args.ablation == "per_row_frozen":
            return p_ein, p_wu
        if args.tied_composer:
            shared_rows = f_ein(E_base_f32, sub_ids, sub_lens)
            return shared_rows, shared_rows
        return f_ein(E_base_f32, sub_ids, sub_lens), g_wu(W_base_f32, sub_ids, sub_lens)

    @torch.no_grad()
    def _audit_and_eval(tag: str, tok_seen: int, mean_loss: float, elapsed_s: float) -> Dict:
        e_rows, w_rows = _current_rows()
        in_emb.weight[num_tid_t] = e_rows.to(dtype=dtype)
        out_head.weight[num_tid_t] = w_rows.to(dtype=dtype)
        ev_gsm = evaluate_gsm8k(
            mod, tok, gsm_items, device,
            tracked_token_set=num_set, unseen_token_set=unseen_num_ids, batch_size=args.eval_bs,
        )
        ev_3d = evaluate_unseen_3digit_arith(mod, tok, heldout_3dig, device, tracked_token_set=unseen_num_ids, batch_size=args.eval_bs)
        e_dig = compute_subspace_energy(e_rows, U_digit)
        ein_cos_seen = float(F.cosine_similarity(e_rows[seen_slots], E_exact_audit[seen_slots], dim=-1).mean().item())
        ein_cos_unseen = float(F.cosine_similarity(e_rows[unseen_slots], E_exact_audit[unseen_slots], dim=-1).mean().item())
        wu_cos_seen = float(F.cosine_similarity(w_rows[seen_slots], W_exact_audit[seen_slots], dim=-1).mean().item())
        wu_cos_unseen = float(F.cosine_similarity(w_rows[unseen_slots], W_exact_audit[unseen_slots], dim=-1).mean().item())
        wu_max_r = float((w_rows.norm(dim=-1) / max(1e-8, med_wu_norm)).max().item())
        rec = {
            "tag": tag,
            "tokens_seen": tok_seen,
            "elapsed_sec": round(elapsed_s, 1),
            "mean_loss": round(mean_loss, 4),
            "gsm8k": ev_gsm,
            "unseen_3dig": ev_3d,
            "E_dig": round(e_dig, 5),
            "ein_cos_seen": round(ein_cos_seen, 4),
            "ein_cos_unseen": round(ein_cos_unseen, 4),
            "wu_cos_seen": round(wu_cos_seen, 4),
            "wu_cos_unseen": round(wu_cos_unseen, 4),
            "wu_max_norm_ratio": round(wu_max_r, 3),
        }
        print(
            f"  [Z31C-LOOP {args.ablation:14s} | {tag:6s} | {tok_seen/1e6:4.2f}M] "
            f"GSM8K={ev_gsm['acc_pct']:5.1f}% (strict {ev_gsm['strict_hash_pct']:4.1f}%) | "
            f"Unseen3D={ev_3d['unseen_3dig_acc_pct']:5.1f}% (emit {ev_3d['unseen_3dig_emitted_pct']:4.1f}%) | "
            f"emit={ev_gsm['token_emission_pct']:.2f}% exp={ev_gsm['item_exposure_pct']:.1f}% | "
            f"E_dig={e_dig:.4f} | cosE={ein_cos_seen:.3f}/{ein_cos_unseen:.3f} cosW={wu_cos_seen:.3f}/{wu_cos_unseen:.3f} | "
            f"WUmax={wu_max_r:.2f}x | {elapsed_s:.0f}s",
            flush=True,
        )
        return rec

    # Build decontaminated token stream EXCLUDING all 200 held-out 3-digit numbers!
    # Target >=5M unique tokens (1 epoch, zero chunk repetition!)
    n_docs_needed = 400 if args.smoke else max(args.cal_docs, 18000)
    cal_texts = load_decontaminated_corpus(n_docs=n_docs_needed, seed=args.seed, math_ratio=0.70, exclude_substrings=heldout_3dig)
    # Tokenize into fixed seq_len chunks, keeping chunks that contain >= 1 seen numeric token
    chunks: List[List[int]] = []
    buf: List[int] = []
    eos_tok = tok.eos_token_id if tok.eos_token_id is not None else 0
    for txt in cal_texts:
        ids = tok.encode(txt, add_special_tokens=False)
        # Double-check zero unseen_num_ids leaked into training stream!
        if any(t in unseen_num_ids for t in ids):
            continue
        buf.extend(ids + [eos_tok])
        while len(buf) >= args.seq_len + 1:
            ch = buf[: args.seq_len + 1]
            buf = buf[args.seq_len + 1 :]
            if any(t in num_set for t in ch):
                chunks.append(ch)
    random.Random(args.seed).shuffle(chunks)
    print(f"  Built {len(chunks)} unique clean chunks (~{len(chunks)*args.seq_len/1e6:.2f}M tok, seq_len={args.seq_len}, 0% unseen 3-digit overlap).", flush=True)

    # Lookup map for differentiable gather inside forward pass
    is_num_mask = torch.zeros(Vb, dtype=torch.bool, device=device)
    tid_to_slot = torch.zeros(Vb, dtype=torch.long, device=device)
    for slot, tid in enumerate(num_ids):
        is_num_mask[tid] = True
        tid_to_slot[tid] = slot

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    total_steps = 40 if args.smoke else args.steps
    warmup_steps = max(5, int(0.05 * total_steps))

    def _lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    # Checkpoints along training (~25%, 50%, 100%)
    eval_steps = sorted({max(1, total_steps // 4), max(1, total_steps // 2), total_steps})
    history: List[Dict] = []
    t0 = time.time()
    history.append(_audit_and_eval("step0", 0, 0.0, 0.0))

    tokens_seen = 0
    loss_window: List[float] = []
    bsz = args.batch_seqs
    grad_accum = 1 if args.smoke else max(1, args.grad_accum)
    use_amp = device.type == "cuda"
    chunk_ptr = 0

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0

        for _ in range(grad_accum):
            batch_chs = [chunks[(chunk_ptr + j) % len(chunks)] for j in range(bsz)]
            chunk_ptr += bsz
            tok_t = torch.tensor(batch_chs, dtype=torch.long, device=device)  # [B, T+1]
            inp_ids = tok_t[:, :-1]  # [B, T]
            tgt_ids = tok_t[:, 1:]   # [B, T]
            tokens_seen += int(inp_ids.numel())

            # Differentiably assemble E_in and W_U for ALL 1,100 numeric rows
            e_rows, w_rows = _current_rows()  # [1100, d] in float32

            # Assemble inputs_embeds [B, T, d] with gradients ONLY on numeric positions
            flat_in = inp_ids.reshape(-1)
            m_in = is_num_mask[flat_in]
            emb_flat = F.embedding(flat_in, E_base_f32)
            if m_in.any():
                emb_flat = emb_flat.clone()
                emb_flat[m_in] = e_rows[tid_to_slot[flat_in[m_in]]]
            inputs_embeds = emb_flat.view(bsz, args.seq_len, d_model).to(dtype=dtype)

            # Forward through 100% FROZEN backbone (only last hidden state needed!)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = mod.model(inputs_embeds=inputs_embeds, use_cache=False)
                    h_last = out.last_hidden_state
            else:
                out = mod.model(inputs_embeds=inputs_embeds, use_cache=False)
                h_last = out.last_hidden_state

            # Live W_U scatter into full weight matrix (only 1,100 rows carry grad -> fast & exact!)
            h_f32 = h_last.float()  # [B, T, d]
            W_full = W_base_f32.clone()
            W_full[num_tid_t] = w_rows
            logits = F.linear(h_f32, W_full)  # [B, T, Vb]

            flat_lg = logits.view(-1, Vb)
            flat_tg = tgt_ids.reshape(-1)
            per_tok_ce = F.cross_entropy(flat_lg, flat_tg, reduction="none")  # [B*T]

            # Upweight numeric target positions (W_U + upstream E_in) and immediate post-numeric tokens (E_in)
            is_num_tgt = is_num_mask[flat_tg].float()
            is_post_num = m_in.float()
            weights = 1.0 + 6.0 * is_num_tgt + 2.0 * is_post_num
            loss = ((per_tok_ce * weights).sum() / weights.sum().clamp_min(1.0)) / float(grad_accum)
            loss.backward()
            step_loss_val += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        loss_window.append(step_loss_val)

        if step in eval_steps:
            ml = sum(loss_window) / max(1, len(loss_window))
            loss_window.clear()
            history.append(_audit_and_eval(f"s{step}", tokens_seen, ml, time.time() - t0))
            arm_key = f"{args.ablation}_tied" if args.tied_composer else args.ablation
            results.setdefault("z31c_break_wall", {})[arm_key] = {
                "model": model_id,
                "ablation": args.ablation,
                "tied_composer": bool(args.tied_composer),
                "lr": args.lr,
                "batch_seqs": args.batch_seqs,
                "grad_accum": grad_accum,
                "total_steps": total_steps,
                "tokens_seen": tokens_seen,
                "n_replaced_tokens": len(num_ids),
                "n_heldout_unseen_3dig": len(unseen_num_ids),
                "history": history,
            }
            save_json_atomic(out_path, results)


# =============================================================================
# MODE 2: COARSER FULL SWAP (Qwen2.5-7B-Instruct -> Llama-3.1Tok)
# =============================================================================
def build_vocab_mapping(
    tok_base,
    tok_donor,
    max_subtokens: int = 12,
) -> Tuple[Dict[int, bytes], Dict[int, bytes], Dict[int, int], List[int], List[List[int]]]:
    base_bytes = build_token_byte_table(tok_base)
    donor_bytes = build_token_byte_table(tok_donor)

    probe_b = tok_base.encode("the", add_special_tokens=False)
    is_sp_base = bool(
        probe_b
        and hasattr(tok_base, "convert_ids_to_tokens")
        and isinstance(tok_base.convert_ids_to_tokens(int(probe_b[0])), str)
        and tok_base.convert_ids_to_tokens(int(probe_b[0])).startswith("\u2581")
    )

    def _is_sp_byte_fallback(bid: int) -> bool:
        if not is_sp_base:
            return False
        ts = tok_base.convert_ids_to_tokens(int(bid))
        return isinstance(ts, str) and len(ts) == 6 and ts.startswith("<0x") and ts.endswith(">")

    # Prefer real pretrained lexical tokens over SentencePiece <0xXX> byte-fallback rows
    # (which sit at early IDs like 771..1026 in Mistral-v0.3 and are never used for ASCII!).
    surf_to_base: Dict[bytes, int] = {}
    for b_id, b_surf in base_bytes.items():
        if b_surf and (not _is_sp_byte_fallback(b_id)) and b_surf not in surf_to_base:
            surf_to_base[b_surf] = b_id
    for b_id, b_surf in base_bytes.items():
        if b_surf and b_surf not in surf_to_base:
            surf_to_base[b_surf] = b_id

    shared_d2b: Dict[int, int] = {}
    new_donor_ids: List[int] = []
    new_donor_subs: List[List[int]] = []

    sp_d = set(getattr(tok_donor, "all_special_ids", []))
    bos_b = getattr(tok_base, "bos_token_id", None)
    eos_b = getattr(tok_base, "eos_token_id", None)
    bos_d = getattr(tok_donor, "bos_token_id", None)
    eos_d = getattr(tok_donor, "eos_token_id", None)
    pad_d = getattr(tok_donor, "pad_token_id", None)

    # Dedicated BOS slot when base needs a distinct BOS (e.g. Llama) and donor has bos_d=None (e.g. Qwen2.5).
    # Skip when bos_b == eos_b (e.g. OLMo-2 / Phi-4-mini <|endoftext|>) so two donor IDs never share identical EOS logits!
    fallback_bos_d: Optional[int] = None
    if bos_b is not None and bos_b != eos_b and bos_d is None:
        cand = pad_d if (pad_d is not None and pad_d != eos_d) else None
        if cand is None:
            for sid in sorted(sp_d):
                if sid != eos_d:
                    cand = sid
                    break
        fallback_bos_d = cand

    for d_id in range(len(tok_donor)):
        if d_id == eos_d and eos_b is not None:
            shared_d2b[d_id] = int(eos_b)
            continue
        if bos_b is not None and (d_id == bos_d or d_id == fallback_bos_d):
            shared_d2b[d_id] = int(bos_b)
            continue
        if d_id in sp_d:
            # Leave unused donor special tokens UNMAPPED (zero rows in E_in/W_U)
            # so they NEVER hijack EOS logits or corrupt generation!
            continue
        surf = donor_bytes.get(d_id, b"")
        if surf in surf_to_base:
            shared_d2b[d_id] = surf_to_base[surf]
        else:
            new_donor_ids.append(d_id)
            s_txt = surf.decode("utf-8", errors="replace")
            sub = tok_base.encode(s_txt, add_special_tokens=False)
            if is_sp_base and (not s_txt.startswith(" ")) and len(sub) >= 2 and base_bytes.get(int(sub[0])) == b" ":
                sub = sub[1:]
            sub = sub[:max_subtokens]
            if not sub:
                sub = [int(eos_b) if eos_b is not None else 0]
            new_donor_subs.append([int(x) for x in sub])

    return base_bytes, donor_bytes, shared_d2b, new_donor_ids, new_donor_subs


def run_coarser_fullswap_pilot(args, device: torch.device, results: Dict, out_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = resolve_hf_model(args.base_model or "Qwen/Qwen2.5-7B-Instruct")
    donor_id = resolve_hf_model(args.donor_tokenizer or "meta-llama/Llama-3.1-8B-Instruct")
    print("=" * 80, flush=True)
    print(f"[Pilot 01 | coarser_fullswap] {base_id} -> {donor_id} | Ablation={args.ablation}", flush=True)
    print("=" * 80, flush=True)

    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(
        tok_base, tok_donor, max_subtokens=args.max_subtokens
    )
    new_set = set(new_ids)
    print(f"  Vocab map: V_B={len(tok_base)}, V_D={len(tok_donor)}, shared={len(shared_d2b)}, new={len(new_ids)}", flush=True)

    rng_ho = random.Random(2028)
    heldout_3dig = sorted(rng_ho.sample([str(n) for n in range(100, 1000)], 200))
    heldout_set = set(heldout_3dig)
    unseen_donor_ids = {
        d_id for d_id in new_ids
        if donor_bytes.get(d_id, b"").decode("utf-8", errors="ignore") in heldout_set
    }
    num_slots = [
        i for i, d_id in enumerate(new_ids)
        if (s := donor_bytes.get(d_id, b"").decode("utf-8", errors="ignore")).isascii() and s.isdigit() and len(s) >= 2
    ]

    cal_texts = load_decontaminated_corpus(
        n_docs=180 if args.smoke else args.cal_docs,
        seed=args.seed,
        math_ratio=0.70,
        exclude_substrings=heldout_3dig,
    )
    base_has_bos = tok_base.bos_token_id is not None
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None
    aligned_pool: List[ByteAlignmentResult] = []
    for txt in cal_texts:
        b_ids = tok_base.encode(txt, add_special_tokens=base_has_bos)[: args.seq_len]
        d_ids = tok_donor.encode(txt, add_special_tokens=base_has_bos)[: args.seq_len]
        if any(t in unseen_donor_ids for t in d_ids):
            continue
        aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
        if aln.feedback_pairs or aln.merge_targets:
            aligned_pool.append(aln)
    print(f"  Aligned {len(aligned_pool)} docs with MERGE/feedback spans (0% unseen 3-digit overlap, base_has_bos={base_has_bos}).", flush=True)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    gsm_items = load_gsm8k_eval(32 if args.smoke else args.eval_n)

    if "coarser_native_gsm8k" not in results:
        nat_eval = evaluate_gsm8k(base_model, tok_base, gsm_items, device, batch_size=args.eval_bs, add_special_tokens=base_has_bos)
        results["coarser_native_gsm8k"] = nat_eval
        save_json_atomic(out_path, results)
        print(f"  [Native Qwen2.5-7B GSM8K] acc={nat_eval['acc_pct']}% (strict {nat_eval['strict_hash_pct']}%)", flush=True)

    sd_b = [tok_base.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = build_digit_orthonormal_basis(base_model.get_input_embeddings().weight[sd_b].detach().float().cpu())

    cfg = LoopAlignConfig(
        d_hidden=args.d_hidden,
        n_heads=8,
        n_layers=2,
        max_subtokens=args.max_subtokens,
        composer_type="unordered" if args.ablation == "unordered" else "order_sensitive",
        stage1_lr=args.lr,
        wu_neg_weight=0.0 if args.ablation == "no_neg_bound" else 0.5,
        wu_neg_k=16,
        wu_neg_margin=0.5,
        topk_kl=256,
        use_bf16_backbone=(device.type == "cuda"),
    )
    trainer = LoopAlignTrainer(
        base_model=base_model,
        donor_vocab_size=len(tok_donor),
        shared_donor_to_base=shared_d2b,
        new_donor_ids=new_ids,
        new_donor_subtokens=new_subs,
        cfg=cfg,
        device=device,
        digit_basis_u=U_digit,
    )

    # Evaluate Step-0 (Piece-Mean baseline) on a copy before training
    num_donor_set = {new_ids[i] for i in num_slots}
    if "coarser_step0_piecemean" not in results:
        student0 = trainer.install_materialized_tables(copy.deepcopy(base_model))
        ev0 = evaluate_gsm8k(
            student0, tok_donor, gsm_items, device,
            tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs,
            add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only,
        )
        ev0_3d = evaluate_unseen_3digit_arith(
            student0, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs,
            add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only,
        )
        del student0
        torch.cuda.empty_cache()
        results["coarser_step0_piecemean"] = {"gsm8k": ev0, "unseen_3dig": ev0_3d}
        save_json_atomic(out_path, results)
        print(
            f"  [Step-0 Piece-Mean Full Swap] GSM8K={ev0['acc_pct']}% (num_emit={ev0['token_emission_pct']}%, num_exp={ev0['item_exposure_pct']}%) | "
            f"Unseen3D={ev0_3d['unseen_3dig_acc_pct']}% (emit={ev0_3d['unseen_3dig_emitted_pct']}%)",
            flush=True,
        )

    rng = random.Random(args.seed)
    n_steps = 30 if args.smoke else args.steps
    warmup_s1 = max(5, int(0.05 * n_steps))

    def _s1_lr(st: int) -> float:
        if st < warmup_s1:
            return float(st + 1) / float(warmup_s1)
        prog = float(st - warmup_s1) / float(max(1, n_steps - warmup_s1))
        return 0.05 + 0.95 * 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * prog))

    sched_s1 = torch.optim.lr_scheduler.LambdaLR(trainer.opt_stage1, lr_lambda=_s1_lr)
    history: List[Dict] = []
    t0 = time.time()

    print(f"  [Step 0 Numeric Geometry] {trainer.audit_geometry(num_slots or None)}", flush=True)
    for step in range(1, n_steps + 1):
        batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
        metrics = trainer.stage1_step(batch)
        sched_s1.step()
        if step == 1 or step % max(1, n_steps // 8) == 0 or step == n_steps:
            geom = trainer.audit_geometry(num_slots or None)
            rec = {"step": step, "elapsed_sec": round(time.time() - t0, 1), **metrics, **geom}
            history.append(rec)
            print(
                f"  [Stage1 {args.ablation:12s} {step:4d}/{n_steps}] loss={metrics['total_loss']:.4f} "
                f"fb_kl={metrics.get('feedback_kl', 0.0):.4f} wu_mae={metrics.get('wu_pos_mae', 0.0):.3f} "
                f"neg_viol={metrics.get('wu_neg_viol_rate', 0.0):.3f} "
                f"E_dig={geom.get('E_dig', -1):.4f} WUmax={geom.get('wu_max_norm_ratio', 0):.2f}x",
                flush=True,
            )

    student = trainer.install_materialized_tables(base_model)
    loop_eval = evaluate_gsm8k(
        student, tok_donor, gsm_items, device,
        tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs,
        add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only,
    )
    loop_3d = evaluate_unseen_3digit_arith(
        student, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs,
        add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only,
    )
    print(
        f"  [LOOP-Align {args.ablation} Full Swap] GSM8K={loop_eval['acc_pct']}% (strict {loop_eval['strict_hash_pct']}%, "
        f"num_emit={loop_eval['token_emission_pct']}%, num_exp={loop_eval['item_exposure_pct']}%) | "
        f"Unseen3D={loop_3d['unseen_3dig_acc_pct']}% (emit={loop_3d['unseen_3dig_emitted_pct']}%)",
        flush=True,
    )

    results.setdefault("coarser_fullswap", {})[args.ablation] = {
        "base_model": base_id,
        "donor_tokenizer": donor_id,
        "ablation": args.ablation,
        "n_steps": n_steps,
        "gsm8k": loop_eval,
        "unseen_3dig": loop_3d,
        "history": history,
    }
    save_json_atomic(out_path, results)


# =============================================================================
# MODE 3: FINER SPLIT BOUNDARY HEALING (Llama-3.1-8B -> Qwen2.5Tok)
# Head-to-head: Byte-Prefix Posterior KL vs. Hard-CE (same top-2 layers + emb!)
# =============================================================================
def run_finer_split_pilot(args, device: torch.device, results: Dict, out_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = resolve_hf_model(args.base_model or "meta-llama/Llama-3.1-8B-Instruct")
    donor_id = resolve_hf_model(args.donor_tokenizer or "Qwen/Qwen2.5-7B-Instruct")
    print("=" * 80, flush=True)
    print(f"[Pilot 01 | finer_split] {base_id} -> {donor_id} | s2_loss={args.s2_loss}", flush=True)
    print("=" * 80, flush=True)

    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(
        tok_base, tok_donor, max_subtokens=args.max_subtokens
    )
    new_set = set(new_ids)

    def _first_donor_id(rem: bytes) -> Optional[int]:
        ids = tok_donor.encode(rem.decode("utf-8", errors="replace"), add_special_tokens=False)
        return int(ids[0]) if ids else None

    prefix_teacher = PrefixTrieTeacher(base_bytes, _first_donor_id, len(tok_donor))

    cal_texts = load_decontaminated_corpus(
        n_docs=180 if args.smoke else args.cal_docs, seed=args.seed, math_ratio=0.70
    )
    # Handle BOS cleanly when base requires BOS (Llama-3.1) and donor lacks bos_token_id (Qwen2.5Tok)
    base_has_bos = tok_base.bos_token_id is not None
    donor_bos_slot: Optional[int] = None
    if base_has_bos:
        if tok_donor.bos_token_id is not None:
            donor_bos_slot = int(tok_donor.bos_token_id)
        else:
            for d_id, b_id in shared_d2b.items():
                if b_id == int(tok_base.bos_token_id):
                    donor_bos_slot = int(d_id)
                    break
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None

    aligned_pool: List[ByteAlignmentResult] = []
    for txt in cal_texts:
        b_ids = tok_base.encode(txt, add_special_tokens=base_has_bos)[: args.seq_len]
        d_raw = tok_donor.encode(txt, add_special_tokens=False)
        d_ids = ([donor_bos_slot] + d_raw)[: args.seq_len] if (base_has_bos and donor_bos_slot is not None) else d_raw[: args.seq_len]
        aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
        if aln.split_targets:
            aligned_pool.append(aln)
    print(f"  Aligned {len(aligned_pool)} docs with SPLIT spans (donor_bos_slot={donor_bos_slot}, donor_eos={donor_eos_only}).", flush=True)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    # Use FP32 master weights on student_model when VRAM >= 70 GB (prevents BF16
    # AdamW rounding underflow at lr=3e-5; autocast runs matmuls in fast BF16!)
    use_fp32_student = (
        device.type == "cuda"
        and torch.cuda.get_device_properties(device).total_memory >= 70 * (1024 ** 3)
    )
    student_model = copy.deepcopy(teacher_model)
    if use_fp32_student:
        student_model = student_model.float()
        print("  [Stage2] Enabled FP32 student master weights (+ BF16 autocast).", flush=True)

    cfg = LoopAlignConfig(
        stage2_lr=args.stage2_lr,
        stage2_unfreeze_top_k_layers=args.top_k_layers,
        stage2_unfreeze_embeddings=True,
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

    gsm_items = load_gsm8k_eval(32 if args.smoke else args.eval_n)
    eval_prepend_bos = donor_bos_slot if (base_has_bos and tok_donor.bos_token_id is None) else None
    eval_add_sp = base_has_bos and (tok_donor.bos_token_id is not None)
    if "finer_native_gsm8k" not in results:
        nat_ev = evaluate_gsm8k(teacher_model, tok_base, gsm_items, device, batch_size=args.eval_bs, add_special_tokens=base_has_bos)
        results["finer_native_gsm8k"] = nat_ev
        save_json_atomic(out_path, results)
        print(f"  [Native Llama-3.1-8B GSM8K] acc={nat_ev['acc_pct']}% (strict {nat_ev['strict_hash_pct']}%)", flush=True)
    if "finer_pre_stage2_gsm8k" not in results:
        pre_ev = evaluate_gsm8k(
            student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
        )
        results["finer_pre_stage2_gsm8k"] = pre_ev
        save_json_atomic(out_path, results)
        print(f"  [Pre-Stage2 Strict Donor GSM8K] acc={pre_ev['acc_pct']}% (strict {pre_ev['strict_hash_pct']}%)", flush=True)

    opt_s2 = trainer.prepare_stage2_optimizer(student_model)
    if use_fp32_student and hasattr(student_model, "gradient_checkpointing_enable"):
        student_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rng = random.Random(args.seed)
    n_steps = 30 if args.smoke else args.steps
    warmup_s2 = max(5, int(0.05 * n_steps))

    def _s2_lr(st: int) -> float:
        if st < warmup_s2:
            return float(st + 1) / float(warmup_s2)
        prog = float(st - warmup_s2) / float(max(1, n_steps - warmup_s2))
        return 0.05 + 0.95 * 0.5 * (1.0 + __import__("math").cos(__import__("math").pi * prog))

    sched_s2 = torch.optim.lr_scheduler.LambdaLR(opt_s2, lr_lambda=_s2_lr)
    history: List[Dict] = []
    t0 = time.time()

    for step in range(1, n_steps + 1):
        batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
        if args.s2_loss == "prefix_kl":
            m = trainer.stage2_step(student_model, opt_s2, batch, prefix_teacher)
        else:
            # Head-to-head Hard Cross-Entropy control on exact same trainable params & docs!
            student_model.train()
            opt_s2.zero_grad(set_to_none=True)
            valid_ce = [a for a in batch if len(a.donor_ids) >= 2]
            ce_sum = 0.0
            for aln in valid_ce:
                d_t = torch.tensor(aln.donor_ids, dtype=torch.long, device=device).unsqueeze(0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lg = student_model(input_ids=d_t[:, :-1], use_cache=False).logits
                l_ce = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), d_t[:, 1:].reshape(-1)) / max(1, len(valid_ce))
                l_ce.backward()
                ce_sum += float(l_ce.detach().item())
            if valid_ce:
                torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
                opt_s2.step()
            m = {"stage2_total_loss": ce_sum, "split_prefix_kl": 0.0, "anchor_kl": 0.0}
        sched_s2.step()

        if step == 1 or step % max(1, n_steps // 8) == 0 or step == n_steps:
            rec = {"step": step, "elapsed_sec": round(time.time() - t0, 1), **m}
            history.append(rec)
            print(
                f"  [Stage2 {args.s2_loss:9s} {step:4d}/{n_steps}] total={m['stage2_total_loss']:.4f} "
                f"split_kl={m['split_prefix_kl']:.4f} anchor_kl={m['anchor_kl']:.4f}",
                flush=True,
            )

    # Also evaluate GSM8K at midpoint on full runs to track healing curve!
    if hasattr(student_model, "gradient_checkpointing_disable"):
        student_model.gradient_checkpointing_disable()
    post_ev = evaluate_gsm8k(
        student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=args.eval_bs,
        add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
    )
    print(f"  [Post-Stage2 {args.s2_loss} GSM8K] acc={post_ev['acc_pct']}% (strict {post_ev['strict_hash_pct']}%, emit={post_ev['token_emission_pct']}%)", flush=True)

    results.setdefault("finer_split", {})[args.s2_loss] = {
        "base_model": base_id,
        "donor_tokenizer": donor_id,
        "s2_loss": args.s2_loss,
        "top_k_layers": args.top_k_layers,
        "n_steps": n_steps,
        "post_stage2_gsm8k": post_ev,
        "history": history,
    }
    save_json_atomic(out_path, results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot 01: LOOP-Align End-to-End GPU Pilot")
    parser.add_argument("--mode", choices=["z31c_break_wall", "coarser_fullswap", "finer_split"], default="z31c_break_wall")
    parser.add_argument("--ablation", choices=["full", "unordered", "per_row_frozen", "no_neg_bound"], default="full")
    parser.add_argument("--s2-loss", choices=["prefix_kl", "ce"], default="prefix_kl")
    parser.add_argument("--base-model", type=str, default=None)
    parser.add_argument("--donor-tokenizer", type=str, default=None)
    parser.add_argument("--steps", type=int, default=305)
    parser.add_argument("--batch-seqs", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--cal-docs", type=int, default=18000)
    parser.add_argument("--d-hidden", type=int, default=512)
    parser.add_argument("--max-subtokens", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--stage2-lr", type=float, default=3e-5)
    parser.add_argument("--top-k-layers", type=int, default=2)
    parser.add_argument("--eval-n", type=int, default=250)
    parser.add_argument("--eval-bs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--tied-composer", action="store_true", help="Share a single composer for E_in and W_U on natively tied models")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "results" / "pilot_01_results.json"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if args.mode == "z31c_break_wall":
        run_z31c_break_wall(args, device, results, out_path)
    elif args.mode == "coarser_fullswap":
        run_coarser_fullswap_pilot(args, device, results, out_path)
    else:
        run_finer_split_pilot(args, device, results, out_path)


if __name__ == "__main__":
    main()
