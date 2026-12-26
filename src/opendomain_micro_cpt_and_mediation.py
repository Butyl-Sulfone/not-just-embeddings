#!/usr/bin/env python3
"""
Open-Domain Brief Prose Training & Multilingual/Code Subspace Mediation
================================================================================
Evaluates brief prose training on open-domain HotpotQA and extends
constituent-subspace causal mediation across non-numeric domains and scripts:

  Part A (`hotpot_cpt`, ~18 min): Open-Domain HotpotQA (n=500, Real Mistral-32k Mask)
      Boundary-Recalibration Brief Prose Training on Pure FineWeb-Edu Prose:
    - 0% HotpotQA, 0% math — pure web prose retokenized with exact V_Llama3.1 \\ ban_mistral32k.
    - Compares two parameter budgets at 0M, 0.5M, 1.0M, 2.0M tokens on Llama-3.1-8B-Instruct:
        (i)  Parameter-efficient `embed_plus_top2` (E_in + W_U + top-2 layers)
        (ii) Full-parameter `full` (lr=1e-5)
    - Tracks Output Split & Both Split SQuAD EM, Token-F1, Mid-Word Truncation, and paired McNemar.

  Part B (`en_proj`, `hanzi_proj`, ~12 min): Zero-Oracle ProjL0(k) (Weights-Only Layer-0 SVD)
      on Non-Numeric Classes:
    - Llama-3.1-8B 1,100 disjoint English lexical words (GSM8K [0:250], locked-exposure):
      FVT-Mean & OLMo-2 OMP-16 Raw vs Zero-Oracle ProjL0(k=8, 16, 32).
    - Qwen2.5-7B 4,000 Chinese Hanzi (MGSM-zh n=250, locked-exposure):
      FVT-Mean Raw vs Zero-Oracle ProjL0(16, 32) & ProjEmb(64).

  Part C (`arabic_mediation`, ~14 min): Arabic Protective U_const Mediation
      on Official TyDiQA-Arabic (n=250, Llama-3.1-8B, disjoint train tokens):
    - 1,100 multi-char Arabic tokens from disjoint TyDiQA-Arabic train (0% val overlap).
    - Locked-exposure Exact vs FVT-Mean Raw vs 3-seed Shared-Rot vs Remove-U_const vs
      Keep-U_const vs Remove-Rand(matched-k) vs Zero-Oracle ProjL0(16).

  Part D (`code_mediation`, ~18 min): Executable Python Code Mediation
      on Full HumanEval (n=164, Qwen2.5-Coder-7B):
    - 1,100 multi-char Python tokens from disjoint code docs (0% HumanEval overlap).
    - Locked-exposure Exact vs FVT-Mean Raw vs 3-seed Shared-Rot vs Remove-U_const vs
      Keep-U_const vs Remove-Rand(matched-k) vs Zero-Oracle ProjL0(16) graded by unit-test Pass@1.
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
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.eval_harness import (
    LOCAL_BENCH_DIR,
    extract_python_code,
    load_hotpotqa_items,
    load_humaneval_items,
    load_mgsm_zh_items,
    run_python_unit_test,
)
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, norm_num
from core.tokenizer_utils import is_pure_english_lexical_word
from cpt_bridge import (
    build_shared_haar_rotated_matrix,
    run_chunked_cpt_loop,
)
from exact_weight_and_nonmath import (
    build_hotpot_gold_context,
    compute_squad_em_f1,
    detect_mid_word_truncation_en,
    extract_hotpot_first_line,
    split_surface_greedy_retained,
)
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem, compute_iterative_omp_matrix
from fairness_mediation_and_phi4_cpt import (
    build_targeted_subspace_mediation,
    compute_weights_only_U_L0_any,
    compute_weights_only_U_emb,
    make_random_orthonormal_basis,
)
from normcap_dial_and_projdigit import _build_orthonormal_basis_from_rows, zero_oracle_proj_out_U
from zett_hypernetwork_audit import _eval_gsm8k_feedback_or_full
from tydiqa_multilingual_audit import (
    _is_arabic_ch,
    _paired_boot_mean_ci,
    build_prompt_ids as build_tydi_prompt_ids,
    evaluate_predictions as eval_tydi_preds,
    load_tydiqa_splits,
    strip_raw as strip_tydi_raw,
)

OUT_JSON = OUT_DIR / "opendomain_micro_cpt_and_mediation_results.json"
CORPUS_55M = Path(os.environ.get("CPT_CORPUS_PATH", str(ROOT.parent / "data" / "cpt_corpus_mixed_55m.jsonl")))
HOTPOT_500 = LOCAL_BENCH_DIR / "hotpotqa_500.json"
HUMANEVAL_164 = LOCAL_BENCH_DIR / "humaneval_164.json"
MGSM_ZH_250 = LOCAL_BENCH_DIR / "mgsm_zh_250.json"

MGSM_ZH_PROMPT_FMT = (
    "问题：{q}\n"
    "请逐步推理，并在最后一行严格按照格式 '#### <数字>' 给出最终答案。\n"
    "解答："
)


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


def strip_hits(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if k != "hits"}


# =============================================================================
# Part A: Open-Domain HotpotQA (n=500) Boundary-Recalibration Brief Prose Training
# =============================================================================
@torch.no_grad()
def eval_hotpot500_chat(
    mod,
    tok,
    prompt_id_lists: List[List[int]],
    golds: List[str],
    ban_ids: Optional[Set[int]],
    eos_set: Set[int],
    pad_id: int,
    device: torch.device,
    bs: int = 50,
    max_new_tokens: int = 40,
) -> Dict:
    Vb = mod.get_output_embeddings().weight.shape[0]
    ban_t = torch.tensor(sorted(i for i in ban_ids if 0 <= i < Vb), dtype=torch.long, device=device) if ban_ids else None
    nl_ids = {tid for tid in range(min(Vb, len(tok))) if "\n" in (decode_piece_surface_fixed(tok, tid) or "")}

    preds_raw: List[str] = []
    for s0 in range(0, len(prompt_id_lists), bs):
        ch = prompt_id_lists[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        out = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = out.past_key_values
        lg = out.logits[:, -1, :]
        if ban_t is not None:
            lg.index_fill_(1, ban_t, -1e9)
        nxt = lg.argmax(dim=-1)
        gens: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        has_content = [False] * B
        for bi in range(B):
            t = int(nxt[bi].item())
            if t in eos_set:
                done[bi] = True
            else:
                gens[bi].append(t)
                if t not in nl_ids:
                    has_content[bi] = True
        cm = msk
        for _ in range(max_new_tokens - 1):
            if all(done):
                break
            cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = mod(input_ids=nxt.unsqueeze(1), attention_mask=cm, past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = out.logits[:, -1, :]
            if ban_t is not None:
                lg.index_fill_(1, ban_t, -1e9)
            nxt = lg.argmax(dim=-1)
            for bi in range(B):
                if not done[bi]:
                    t = int(nxt[bi].item())
                    if t in eos_set or (has_content[bi] and t in nl_ids):
                        done[bi] = True
                    else:
                        gens[bi].append(t)
                        if t not in nl_ids:
                            has_content[bi] = True
        for g in gens:
            preds_raw.append(tok.decode(g, skip_special_tokens=True))

    ems, f1s, truncs = [], [], []
    for pr, gd in zip(preds_raw, golds):
        ans = extract_hotpot_first_line(pr)
        em, f1, _, _ = compute_squad_em_f1(ans, gd)
        ems.append(1 if em >= 1.0 else 0)
        f1s.append(float(f1))
        truncs.append(1 if detect_mid_word_truncation_en(ans, gd) else 0)
    return {
        "n": len(golds),
        "em_pct": round(float(np.mean(ems) * 100.0), 2),
        "f1_pct": round(float(np.mean(f1s) * 100.0), 2),
        "mid_word_trunc_pct": round(float(np.mean(truncs) * 100.0), 2),
        "hits": ems,
        "f1_vals": f1s,
    }


def run_hotpot500_micro_cpt(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    blk = results.setdefault("hotpot500_micro_cpt", {})
    if blk.get("_done"):
        print("[SKIP] hotpot500_micro_cpt already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Open-Domain HotpotQA (n=500, Real Mistral-32k Mask) Web-Only Micro-CPT", flush=True)
    print("=" * 78, flush=True)

    items = load_hotpotqa_items(500)
    golds = [it["answer"].strip() for it in items]

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    tok_m = AutoTokenizer.from_pretrained(resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3"), local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs = {decode_piece_surface_fixed(tok_m, tid) for tid in range(len(tok_m))}
    mistral_surfs.discard(None)
    del tok_m

    Vlim = len(tok)
    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
    special_ids = set(tok.all_special_ids)
    ban_mistral: Set[int] = set()
    ret_lookup: Dict[str, int] = {}
    for tid, s in surf_map.items():
        if tid in special_ids or not s or "\ufffd" in s or not s.isascii():
            continue
        core = s[1:] if s.startswith(" ") else s
        if len(core) >= 2 and core.isalpha() and (s not in mistral_surfs):
            ban_mistral.add(tid)
    for tid, s in surf_map.items():
        if tid in special_ids or tid in ban_mistral or not s or "\ufffd" in s or len(s) > 4:
            continue
        if s not in ret_lookup:
            ret_lookup[s] = tid

    # Precompute splitter cache for fast O(1) retokenization of web prose & prompts
    split_cache: Dict[int, List[int]] = {}

    def split_tid(tid: int) -> List[int]:
        if tid not in ban_mistral:
            return [tid]
        if tid in split_cache:
            return split_cache[tid]
        s = surf_map.get(tid, "")
        out = split_surface_greedy_retained(s, ret_lookup, lambda ch: tok.encode(ch, add_special_tokens=False))
        out = [x for x in out if x not in ban_mistral]
        if not out:
            out = [tok.encode(ch, add_special_tokens=False)[0] for ch in s if tok.encode(ch, add_special_tokens=False)]
        split_cache[tid] = out if out else [tid]
        return split_cache[tid]

    def encode_chat_hotpot(it: Dict) -> List[int]:
        ctx = build_hotpot_gold_context(it)
        msg = (
            "Read the passages and answer the question with ONLY the exact short answer "
            "(a name, phrase, year, yes, or no). Do not include any explanation or extra words.\n\n"
            f"Passages:\n{ctx}\n\n"
            f"Question: {it['question'].strip()}"
        )
        txt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        return tok.encode(txt, add_special_tokens=False)

    native_prompts = [encode_chat_hotpot(it) for it in items]
    split_prompts = [[x for t in p for x in split_tid(t)] for p in native_prompts]

    # Build 2.1M token PURE FineWeb-Edu web-prose stream (0% HotpotQA, 0% math!) tokenized with ban_mistral split!
    hp_q_norms = {it["question"].strip().lower()[:60] for it in items}
    eos_id = int(tok.eos_token_id)
    web_stream: List[int] = []
    n_web_docs = 0
    with CORPUS_55M.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("src") != "web":
                continue
            txt = d.get("text", "")
            if not txt:
                continue
            low = txt.lower()
            if any(q in low for q in list(hp_q_norms)[:10]):  # fast guard
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            for t in ids:
                web_stream.extend(split_tid(t))
            web_stream.append(eos_id)
            n_web_docs += 1
            if len(web_stream) >= 2_100_000:
                break
    web_stream = web_stream[:2_100_000]
    n_masked_in_stream = sum(1 for t in web_stream if t in ban_mistral)
    blk["mask_count"] = len(ban_mistral)
    blk["web_stream_docs"] = n_web_docs
    blk["web_stream_tokens"] = len(web_stream)
    blk["masked_tokens_leaked_in_stream"] = n_masked_in_stream
    print(f"  [EXP] HotpotQA-500 Mistral mask={len(ban_mistral)} | pure web stream={len(web_stream):,} toks ({n_web_docs} docs, leaked_banned={n_masked_in_stream})", flush=True)

    # Run TWO arms: (1) parameter-efficient E_in + W_U + top-2 layers, (2) full-parameter micro-CPT
    for arm_name, train_mode, lr in [
        ("peft_embed_wu_top2", "embed_plus_top2", 5e-5),
        ("full_param_micro_cpt", "full", 1e-5),
    ]:
        a_dict = blk.setdefault(arm_name, {})
        if a_dict.get("_done"):
            print(f"  [SKIP] hotpot500 {arm_name} already done.", flush=True)
            continue

        print(f"\n  >>> [EXP] Starting {arm_name} (mode={train_mode}, lr={lr})", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        Vb = mod.get_output_embeddings().weight.shape[0]
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

        ck_store = a_dict.setdefault("checkpoints", {})

        # Evaluate native once on step 0 of first arm
        if "native_baseline" not in blk:
            mod.eval()
            ev_nat = eval_hotpot500_chat(mod, tok, native_prompts, golds, None, eos_set, pad_id, device, bs=50)
            blk["native_baseline"] = {k: v for k, v in ev_nat.items() if k not in ("hits", "f1_vals")}
            print(f"  [EXP] Native HotpotQA-500: EM={ev_nat['em_pct']}% | F1={ev_nat['f1_pct']}%", flush=True)
            _save(results)

        def _ev_hp(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            ev_out = eval_hotpot500_chat(mod, tok, native_prompts, golds, ban_mistral, eos_set, pad_id, device, bs=50)
            ev_bth = eval_hotpot500_chat(mod, tok, split_prompts, golds, ban_mistral, eos_set, pad_id, device, bs=50)
            ck_store[str(ck_tok)] = {
                "tokens": ck_tok,
                "output_split": {k: v for k, v in ev_out.items() if k not in ("hits", "f1_vals")},
                "both_split": {k: v for k, v in ev_bth.items() if k not in ("hits", "f1_vals")},
                "out_hits": ev_out["hits"],
                "both_hits": ev_bth["hits"],
                "mean_loss": round(mean_loss, 4),
                "elapsed_min": round(elapsed_min, 2),
            }
            print(
                f"    [OpenDomain {arm_name} @ {ck_tok/1e6:.1f}M] OutSplit EM={ev_out['em_pct']}% F1={ev_out['f1_pct']}% (trunc {ev_out['mid_word_trunc_pct']}%) | "
                f"BothSplit EM={ev_bth['em_pct']}% F1={ev_bth['f1_pct']}% (trunc {ev_bth['mid_word_trunc_pct']}%) ({elapsed_min:.1f}m)",
                flush=True,
            )
            _save(results)
            mod.train()
            if train_mode == "full" and hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        _ev_hp(0, 0.0, 0.0)

        # Custom clean chunked CPT loop supporting embed_plus_top2 OR full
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
        a_dict["n_trainable_params"] = sum(p.numel() for p in trainable)
        a_dict["pct_trainable_params"] = round(100.0 * a_dict["n_trainable_params"] / sum(p.numel() for p in mod.parameters()), 2)
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, fused=True)

        seq_len, micro_bs, grad_accum = 1024, 4, 16  # eff_bs = 65,536 toks
        ckpts = [500_000, 1_000_000, 2_000_000]
        n_seqs = (len(web_stream) - 1) // seq_len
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
            batch = [web_stream[bi * seq_len : (bi + 1) * seq_len + 1] for bi in range(s0, min(s0 + micro_bs, n_seqs))]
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
                _ev_hp(ckpts[next_ci], w_loss / max(1, w_cnt), (time.time() - t0) / 60.0)
                w_loss, w_cnt = 0.0, 0
                next_ci += 1

        # Paired McNemar vs 0M
        h0_out = ck_store["0"]["out_hits"]
        h0_bth = ck_store["0"]["both_hits"]
        a_dict["mcnemar_vs_0m"] = {
            str(c): {
                "output_split": _paired_mcnemar_exact(ck_store[str(c)]["out_hits"], h0_out),
                "both_split": _paired_mcnemar_exact(ck_store[str(c)]["both_hits"], h0_bth),
            }
            for c in ckpts
            if str(c) in ck_store
        }
        # Strip raw hit arrays from checkpoints after saving McNemar
        for k in list(ck_store.keys()):
            ck_store[k].pop("out_hits", None)
            ck_store[k].pop("both_hits", None)
        a_dict["_done"] = True
        _save(results)
        del mod, opt
        clear_mem()

    blk["_done"] = True
    _save(results)


# =============================================================================
# Parts B1 & C: Llama-3.1-8B Zero-Oracle ProjL0 on English Words & Arabic TyDiQA Mediation
# =============================================================================
@torch.no_grad()
def eval_locked_generic_text(
    mod,
    tok,
    prompt_id_lists: List[List[int]],
    target_ids: List[int],
    E_orig_dev: torch.Tensor,
    E_new_cpu: torch.Tensor,
    eos_set: Set[int],
    pad_id: int,
    device: torch.device,
    max_new_tokens: int = 48,
    bs: int = 50,
) -> List[str]:
    E_emb = mod.get_input_embeddings().weight
    tid_t = torch.tensor(target_ids, dtype=torch.long, device=device)
    E_new_dev = E_new_cpu.to(device=device, dtype=E_emb.dtype)
    preds: List[str] = []
    for s0 in range(0, len(prompt_id_lists), bs):
        ch = prompt_id_lists[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        E_emb.copy_(E_orig_dev)
        out = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        E_emb[tid_t] = E_new_dev
        gens: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        for bi in range(B):
            t = int(nxt[bi].item())
            if t in eos_set:
                done[bi] = True
            else:
                gens[bi].append(t)
        cm = msk
        for _ in range(max_new_tokens - 1):
            if all(done):
                break
            cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = mod(input_ids=nxt.unsqueeze(1), attention_mask=cm, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            for bi in range(B):
                if not done[bi]:
                    t = int(nxt[bi].item())
                    if t in eos_set:
                        done[bi] = True
                    else:
                        gens[bi].append(t)
        E_emb.copy_(E_orig_dev)
        for g in gens:
            preds.append(tok.decode(g, skip_special_tokens=True))
    return preds


def build_fvt_char_mean_rows(tok, E_base_cpu: torch.Tensor, target_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build character-mean FVT rows (norm-matched to exact row) and constituent subspace U_const."""
    Vlim = min(E_base_cpu.shape[0], len(tok))
    E_gt = E_base_cpu[target_ids]
    M_fvt = torch.zeros_like(E_gt)
    const_tids: Set[int] = set()
    for i, tid in enumerate(target_ids):
        s = decode_piece_surface_fixed(tok, tid) or ""
        c_ids = []
        for ch in s:
            enc = tok.encode(ch, add_special_tokens=False)
            for e in enc:
                if e < Vlim and e != tid:
                    c_ids.append(e)
                    const_tids.add(e)
        if c_ids:
            M_fvt[i] = E_base_cpu[c_ids].mean(dim=0)
        else:
            M_fvt[i] = E_base_cpu.mean(dim=0)
    M_fvt = F.normalize(M_fvt, dim=-1) * E_gt.norm(dim=-1, keepdim=True)
    U_const = _build_orthonormal_basis_from_rows(E_base_cpu[sorted(const_tids)])
    return M_fvt, U_const


def run_llama31_en_and_arabic(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    need_b1 = not results.get("en_lex_projL0", {}).get("_done")
    need_c = not results.get("arabic_tydiqa_mediation", {}).get("_done")
    if not need_b1 and not need_c:
        print("[SKIP] English ProjL0 and Arabic mediation already done.", flush=True)
        return

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    W_orig_dev = mod.get_output_embeddings().weight.detach().clone()
    E_base_cpu = E_orig_dev.float().cpu()

    # Precompute weights-only U_L0 for k=8, 16, 32
    U_L0_32 = compute_weights_only_U_L0_any(mod, k=32)
    U_L0_16 = U_L0_32[:, :16].contiguous()
    U_L0_8 = U_L0_32[:, :8].contiguous()

    # --- Part B1: Zero-Oracle ProjL0 on Disjoint English Words (FVT-Mean + OMP-16) ---
    if need_b1:
        print("\n=== Part B1: Zero-Oracle ProjL0(k) on Llama-3.1 English Lexical Words ===", flush=True)
        gsm_all = load_full_gsm8k_1319()
        p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
        g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]
        num_set = {tid for tid in range(Vlim) if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3}
        lex_cnt = Counter()
        for it in gsm_all[250:550]:
            for tid in tok.encode(it["answer"], add_special_tokens=False):
                if tid < Vlim and tid not in num_set:
                    s = decode_piece_surface_fixed(tok, tid)
                    if s and is_pure_english_lexical_word(s) and len(s.strip()) >= 3:
                        lex_cnt[tid] += 1
        lex_ids = [t for t, _ in lex_cnt.most_common(1100)]
        tid_t = torch.tensor(lex_ids, dtype=torch.long, device=device)
        M_fvt_lex, _ = build_fvt_char_mean_rows(tok, E_base_cpu, lex_ids)

        b1_res: Dict = {"n_lex_ids": len(lex_ids), "fvt_mean": {}}
        ev_raw = _eval_gsm8k_feedback_or_full(mod, tok, p_gsm, g_gsm, tid_t, E_orig_dev, W_orig_dev, M_fvt_lex, None, eos_l, pad_id, device, locked_feedback_only=True)
        b1_res["fvt_mean"]["raw"] = strip_hits(ev_raw)
        print(f"  [En-ProjL0] FVT-Mean English Raw: {ev_raw['acc_pct']}%", flush=True)
        for k, Uk in [(8, U_L0_8), (16, U_L0_16), (32, U_L0_32)]:
            Mp = zero_oracle_proj_out_U(M_fvt_lex, Uk)
            evp = _eval_gsm8k_feedback_or_full(mod, tok, p_gsm, g_gsm, tid_t, E_orig_dev, W_orig_dev, Mp, None, eos_l, pad_id, device, locked_feedback_only=True)
            mcn = _paired_mcnemar_exact(evp["hits"], ev_raw["hits"])
            b1_res["fvt_mean"][f"projL0_{k}"] = {**strip_hits(evp), "mcnemar_vs_raw": mcn}
            print(f"  [En-ProjL0] FVT-Mean + Zero-Oracle ProjL0({k}): {evp['acc_pct']}% (diff={mcn['diff_pp']:+.1f}pp, p={mcn['mcnemar_p']:.3g})", flush=True)

        # Also test OLMo-2 -> Llama-3.1 cross-model OMP-16 on the exact same 1,100 disjoint lexical words!
        dp = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
        tok_d = AutoTokenizer.from_pretrained(dp, local_files_only=LOCAL_FILES_ONLY)
        mod_d = AutoModelForCausalLM.from_pretrained(dp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
        E_d = mod_d.get_input_embeddings().weight.detach().float().cpu()
        del mod_d
        clear_mem()

        b_s = {decode_piece_surface_fixed(tok, tid): tid for tid in range(Vlim) if decode_piece_surface_fixed(tok, tid)}
        d_s = {decode_piece_surface_fixed(tok_d, tid): tid for tid in range(min(E_d.shape[0], len(tok_d))) if decode_piece_surface_fixed(tok_d, tid)}
        lex_set = set(lex_ids)
        sh_b, sh_d = [], []
        for s, btid in b_s.items():
            if btid in lex_set or btid in num_set:
                continue
            dtid = d_s.get(s)
            if dtid is not None:
                sh_b.append(btid)
                sh_d.append(dtid)
        valid_lex_ids = [t for t in lex_ids if decode_piece_surface_fixed(tok, t) in d_s]
        q_d = [d_s[decode_piece_surface_fixed(tok, t)] for t in valid_lex_ids]
        M_omp_lex, _, _ = compute_iterative_omp_matrix(E_d[q_d], E_d[sh_d], E_base_cpu[sh_b], None, device, k_omp=16)
        med_n = float(E_base_cpu.norm(dim=-1).median().item())
        M_omp_lex = F.normalize(M_omp_lex, dim=-1) * med_n
        tid_v = torch.tensor(valid_lex_ids, dtype=torch.long, device=device)
        b1_res["omp16_lex"] = {"n_valid_lex": len(valid_lex_ids), "cos_raw": round(float(F.cosine_similarity(M_omp_lex, E_base_cpu[valid_lex_ids], dim=-1).mean().item()), 4)}
        ev_oraw = _eval_gsm8k_feedback_or_full(mod, tok, p_gsm, g_gsm, tid_v, E_orig_dev, W_orig_dev, M_omp_lex, None, eos_l, pad_id, device, locked_feedback_only=True)
        b1_res["omp16_lex"]["raw"] = strip_hits(ev_oraw)
        print(f"  [En-ProjL0] OMP-16 English Raw ({len(valid_lex_ids)} tok, cos={b1_res['omp16_lex']['cos_raw']}): {ev_oraw['acc_pct']}%", flush=True)
        for k, Uk in [(16, U_L0_16), (32, U_L0_32)]:
            Mp = zero_oracle_proj_out_U(M_omp_lex, Uk)
            evp = _eval_gsm8k_feedback_or_full(mod, tok, p_gsm, g_gsm, tid_v, E_orig_dev, W_orig_dev, Mp, None, eos_l, pad_id, device, locked_feedback_only=True)
            mcn = _paired_mcnemar_exact(evp["hits"], ev_oraw["hits"])
            b1_res["omp16_lex"][f"projL0_{k}"] = {**strip_hits(evp), "mcnemar_vs_raw": mcn}
            print(f"  [En-ProjL0] OMP-16 English + Zero-Oracle ProjL0({k}): {evp['acc_pct']}% (diff={mcn['diff_pp']:+.1f}pp, p={mcn['mcnemar_p']:.3g})", flush=True)

        b1_res["_done"] = True
        results["en_lex_projL0"] = b1_res
        _save(results)

    # --- Part C: Arabic TyDiQA (n=250) Protective U_const Causal Mediation ---
    if need_c:
        print("\n=== Part C: Protective U_const Mediation on Official TyDiQA-Arabic (n=250) ===", flush=True)
        eval_by_l, cal_by_l = load_tydiqa_splits(["arabic"], n_eval=250, n_cal=400)
        ar_eval = eval_by_l["arabic"]
        ar_train = cal_by_l["arabic"]

        # Harvest top 1,100 multi-char Arabic tokens strictly from disjoint TyDiQA-Arabic train!
        ar_cnt = Counter()
        for it in ar_train:
            txt = f"{it['context']} {it['question']} {' '.join(it['answers'][:1])}"
            for tid in tok.encode(txt, add_special_tokens=False):
                if tid < Vlim:
                    s = decode_piece_surface_fixed(tok, tid) or ""
                    if sum(1 for c in s if _is_arabic_ch(c)) >= 2:
                        ar_cnt[tid] += 1
        ar_ids = [t for t, _ in ar_cnt.most_common(1100)]
        E_gt_ar = E_base_cpu[ar_ids]
        M_fvt_ar, U_const_ar = build_fvt_char_mean_rows(tok, E_base_cpu, ar_ids)
        cos_ar = float(F.cosine_similarity(M_fvt_ar, E_gt_ar, dim=-1).mean().item())
        print(f"  [Arabic-Med] Disjoint Arabic tokens={len(ar_ids)}, rank(U_const)={U_const_ar.shape[1]}, cos={cos_ar:.4f}", flush=True)

        ar_prompts = [build_tydi_prompt_ids(tok, it) for it in ar_eval]

        def _run_ar(M_mat: torch.Tensor) -> Dict:
            pr = eval_locked_generic_text(mod, tok, ar_prompts, ar_ids, E_orig_dev, M_mat, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            return eval_tydi_preds(pr, ar_eval)

        ev_ex = _run_ar(E_gt_ar)
        ev_nat = _run_ar(M_fvt_ar)
        ev_pl0 = _run_ar(zero_oracle_proj_out_U(M_fvt_ar, U_L0_16))

        rot_f1s, rem_f1s, kp_f1s, rnd_f1s = [], [], [], []
        rot_ems, rem_ems, kp_ems, rnd_ems = [], [], [], []
        rem27_ev, kp27_ev, rnd27_ev, rot27_ev = None, None, None, None
        for sd in [2027, 2028, 2029]:
            Mr, _ = build_shared_haar_rotated_matrix(E_gt_ar, M_fvt_ar, seed=sd)
            Mrem, _ = build_targeted_subspace_mediation(E_gt_ar, M_fvt_ar, U_const_ar, mode="remove_U", seed=sd)
            Mkp, _ = build_targeted_subspace_mediation(E_gt_ar, M_fvt_ar, U_const_ar, mode="keep_U_only", seed=sd)
            Urnd = make_random_orthonormal_basis(E_gt_ar.shape[1], U_const_ar.shape[1], seed=sd + 8888)
            Mrnd, _ = build_targeted_subspace_mediation(E_gt_ar, M_fvt_ar, Urnd, mode="remove_U", seed=sd)
            er, erm, ek, en = _run_ar(Mr), _run_ar(Mrem), _run_ar(Mkp), _run_ar(Mrnd)
            rot_f1s.append(er["char_f1_pct"]); rem_f1s.append(erm["char_f1_pct"]); kp_f1s.append(ek["char_f1_pct"]); rnd_f1s.append(en["char_f1_pct"])
            rot_ems.append(er["em_pct"]); rem_ems.append(erm["em_pct"]); kp_ems.append(ek["em_pct"]); rnd_ems.append(en["em_pct"])
            if sd == 2027:
                rot27_ev, rem27_ev, kp27_ev, rnd27_ev = er, erm, ek, en

        print(
            f"  [Arabic-Med] TyDiQA-Arabic Char-F1: Exact={ev_ex['char_f1_pct']}% | Nat={ev_nat['char_f1_pct']}% | "
            f"Rot3s={np.mean(rot_f1s):.1f}% | RemU={np.mean(rem_f1s):.1f}% | KeepU={np.mean(kp_f1s):.1f}% | "
            f"Rand(k={U_const_ar.shape[1]})={np.mean(rnd_f1s):.1f}% | ProjL0(16)={ev_pl0['char_f1_pct']}%",
            flush=True,
        )
        results["arabic_tydiqa_mediation"] = {
            "n_ar_ids": len(ar_ids),
            "rank_U_const": int(U_const_ar.shape[1]),
            "cos_fvt_mean": round(cos_ar, 4),
            "exact": strip_tydi_raw(ev_ex),
            "natural_fvt": strip_tydi_raw(ev_nat),
            "projL0_16": strip_tydi_raw(ev_pl0),
            "rot_3s_charf1_mean": round(float(np.mean(rot_f1s)), 2),
            "rot_3s_charf1_accs": rot_f1s,
            "rem_Uconst_3s_charf1_mean": round(float(np.mean(rem_f1s)), 2),
            "rem_Uconst_3s_charf1_accs": rem_f1s,
            "keep_Uconst_3s_charf1_mean": round(float(np.mean(kp_f1s)), 2),
            "keep_Uconst_3s_charf1_accs": kp_f1s,
            "rem_randk_3s_charf1_mean": round(float(np.mean(rnd_f1s)), 2),
            "rem_randk_3s_charf1_accs": rnd_f1s,
            "rot_3s_em_mean": round(float(np.mean(rot_ems)), 2),
            "rem_Uconst_3s_em_mean": round(float(np.mean(rem_ems)), 2),
            "keep_Uconst_3s_em_mean": round(float(np.mean(kp_ems)), 2),
            "rem_randk_3s_em_mean": round(float(np.mean(rnd_ems)), 2),
            "boot_charf1_remU_vs_nat": _paired_boot_mean_ci(rem27_ev["char_f1_vals"], ev_nat["char_f1_vals"]),
            "boot_charf1_keepU_vs_nat": _paired_boot_mean_ci(kp27_ev["char_f1_vals"], ev_nat["char_f1_vals"]),
            "boot_charf1_randk_vs_nat": _paired_boot_mean_ci(rnd27_ev["char_f1_vals"], ev_nat["char_f1_vals"]),
            "boot_charf1_projL0_vs_nat": _paired_boot_mean_ci(ev_pl0["char_f1_vals"], ev_nat["char_f1_vals"]),
            "mcnemar_em_remU_vs_nat": _paired_mcnemar_exact(rem27_ev["em_hits"], ev_nat["em_hits"]),
            "_done": True,
        }
        _save(results)

    del mod
    clear_mem()


# =============================================================================
# Part B2: Qwen2.5-7B Zero-Oracle ProjL0 / ProjEmb on Chinese Hanzi
# =============================================================================
def run_hanzi_proj(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    if results.get("hanzi_projL0", {}).get("_done"):
        print("[SKIP] hanzi_projL0 already done.", flush=True)
        return
    print("\n=== Part B2: Zero-Oracle ProjL0 / ProjEmb on Qwen2.5-7B Chinese Hanzi ===", flush=True)
    mp = resolve_model_id("Qwen/Qwen2.5-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    W_orig_dev = mod.get_output_embeddings().weight.detach().clone()
    E_base_cpu = E_orig_dev.float().cpu()

    mgsm_zh = load_mgsm_zh_items(250)
    p_zh = [MGSM_ZH_PROMPT_FMT.format(q=it["question"]) for it in mgsm_zh]
    g_zh = [norm_num(str(it["answer_number"])) for it in mgsm_zh]

    # Collect multi-char CJK tokens (up to 4,000, Table 9A / 10C protocol)
    hanzi_ids = []
    for tid in range(Vlim):
        s = decode_piece_surface_fixed(tok, tid) or ""
        cjk = [c for c in s if "\u4e00" <= c <= "\u9fff"]
        if len(cjk) >= 2 and len(cjk) == len(s.strip()):
            hanzi_ids.append(tid)
            if len(hanzi_ids) >= 4000:
                break
    M_fvt_hz, _ = build_fvt_char_mean_rows(tok, E_base_cpu, hanzi_ids)
    tid_t = torch.tensor(hanzi_ids, dtype=torch.long, device=device)

    U_L0_32 = compute_weights_only_U_L0_any(mod, k=32)
    U_L0_16 = U_L0_32[:, :16].contiguous()
    U_emb_64 = compute_weights_only_U_emb(E_base_cpu, set(hanzi_ids), k=64)

    ev_ex = _eval_gsm8k_feedback_or_full(mod, tok, p_zh, g_zh, tid_t, E_orig_dev, W_orig_dev, E_base_cpu[hanzi_ids], None, eos_l, pad_id, device, locked_feedback_only=True)
    ev_raw = _eval_gsm8k_feedback_or_full(mod, tok, p_zh, g_zh, tid_t, E_orig_dev, W_orig_dev, M_fvt_hz, None, eos_l, pad_id, device, locked_feedback_only=True)
    res_b2 = {"n_hanzi": len(hanzi_ids), "exact": strip_hits(ev_ex), "raw_fvt": strip_hits(ev_raw)}
    print(f"  [Hanzi-Proj] Qwen2.5 Hanzi: Exact={ev_ex['acc_pct']}% | Raw FVT={ev_raw['acc_pct']}%", flush=True)
    for name, Uk in [("projL0_16", U_L0_16), ("projL0_32", U_L0_32), ("projEmb_64", U_emb_64)]:
        Mp = zero_oracle_proj_out_U(M_fvt_hz, Uk)
        evp = _eval_gsm8k_feedback_or_full(mod, tok, p_zh, g_zh, tid_t, E_orig_dev, W_orig_dev, Mp, None, eos_l, pad_id, device, locked_feedback_only=True)
        mcn = _paired_mcnemar_exact(evp["hits"], ev_raw["hits"])
        res_b2[name] = {**strip_hits(evp), "mcnemar_vs_raw": mcn}
        print(f"  [Hanzi-Proj] Qwen2.5 Hanzi + Zero-Oracle {name}: {evp['acc_pct']}% (diff={mcn['diff_pp']:+.1f}pp, p={mcn['mcnemar_p']:.3g})", flush=True)

    res_b2["_done"] = True
    results["hanzi_projL0"] = res_b2
    _save(results)
    del mod
    clear_mem()


# =============================================================================
# Part D: Python Code Mediation (HumanEval n=164)
# =============================================================================
def run_code_mediation(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    if results.get("python_code_mediation", {}).get("_done"):
        print("[SKIP] python_code_mediation already done.", flush=True)
        return
    print("\n=== Part D: U_const Mediation on Executable Python Code (HumanEval n=164) ===", flush=True)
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
    U_L0_16 = compute_weights_only_U_L0_any(mod, k=16)

    he_items = load_humaneval_items(164)
    # Harvest top 1,100 multi-char ASCII code identifier/keyword tokens strictly from disjoint cpt_corpus code docs!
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
    cos_c = float(F.cosine_similarity(M_fvt_c, E_gt_c, dim=-1).mean().item())
    print(f"  [Code-Med] Disjoint Python tokens={len(code_ids)}, rank(U_const)={U_const_c.shape[1]}, cos={cos_c:.4f}", flush=True)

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
    ev_nat = _run_he(M_fvt_c)
    ev_pl0 = _run_he(zero_oracle_proj_out_U(M_fvt_c, U_L0_16))

    rot_p, rem_p, kp_p, rnd_p = [], [], [], []
    rot27, rem27, kp27, rnd27 = None, None, None, None
    for sd in [2027, 2028, 2029]:
        Mr, _ = build_shared_haar_rotated_matrix(E_gt_c, M_fvt_c, seed=sd)
        Mrem, _ = build_targeted_subspace_mediation(E_gt_c, M_fvt_c, U_const_c, mode="remove_U", seed=sd)
        Mkp, _ = build_targeted_subspace_mediation(E_gt_c, M_fvt_c, U_const_c, mode="keep_U_only", seed=sd)
        Urnd = make_random_orthonormal_basis(E_gt_c.shape[1], U_const_c.shape[1], seed=sd + 7777)
        Mrnd, _ = build_targeted_subspace_mediation(E_gt_c, M_fvt_c, Urnd, mode="remove_U", seed=sd)
        er, erm, ek, en = _run_he(Mr), _run_he(Mrem), _run_he(Mkp), _run_he(Mrnd)
        rot_p.append(er["pass1_pct"]); rem_p.append(erm["pass1_pct"]); kp_p.append(ek["pass1_pct"]); rnd_p.append(en["pass1_pct"])
        if sd == 2027:
            rot27, rem27, kp27, rnd27 = er, erm, ek, en

    print(
        f"  [Code-Med] HumanEval Pass@1: Exact={ev_ex['pass1_pct']}% | Nat={ev_nat['pass1_pct']}% | "
        f"Rot3s={np.mean(rot_p):.1f}% | RemU={np.mean(rem_p):.1f}% | KeepU={np.mean(kp_p):.1f}% | "
        f"Rand(k={U_const_c.shape[1]})={np.mean(rnd_p):.1f}% | ProjL0(16)={ev_pl0['pass1_pct']}%",
        flush=True,
    )
    results["python_code_mediation"] = {
        "n_code_ids": len(code_ids),
        "rank_U_const": int(U_const_c.shape[1]),
        "cos_fvt_mean": round(cos_c, 4),
        "exact": strip_hits(ev_ex),
        "natural_fvt": strip_hits(ev_nat),
        "projL0_16": strip_hits(ev_pl0),
        "rot_3s_pass1_mean": round(float(np.mean(rot_p)), 2),
        "rot_3s_pass1_accs": rot_p,
        "rem_Uconst_3s_pass1_mean": round(float(np.mean(rem_p)), 2),
        "rem_Uconst_3s_pass1_accs": rem_p,
        "keep_Uconst_3s_pass1_mean": round(float(np.mean(kp_p)), 2),
        "keep_Uconst_3s_pass1_accs": kp_p,
        "rem_randk_3s_pass1_mean": round(float(np.mean(rnd_p)), 2),
        "rem_randk_3s_pass1_accs": rnd_p,
        "mcnemar_remU_vs_nat": _paired_mcnemar_exact(rem27["hits"], ev_nat["hits"]),
        "mcnemar_keepU_vs_nat": _paired_mcnemar_exact(kp27["hits"], ev_nat["hits"]),
        "mcnemar_randk_vs_nat": _paired_mcnemar_exact(rnd27["hits"], ev_nat["hits"]),
        "mcnemar_projL0_vs_nat": _paired_mcnemar_exact(ev_pl0["hits"], ev_nat["hits"]),
        "_done": True,
    }
    _save(results)
    del mod
    clear_mem()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["hotpot_cpt", "en_proj", "arabic_mediation", "hanzi_proj", "code_mediation"],
        choices=["hotpot_cpt", "en_proj", "arabic_mediation", "hanzi_proj", "code_mediation"],
    )
    args = parser.parse_args()
    parts = {p.lower() for p in args.parts}

    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "opendomain_micro_cpt_and_mediation"

    if "hotpot_cpt" in parts:
        run_hotpot500_micro_cpt(results, device, dtype)
    if "en_proj" in parts or "arabic_mediation" in parts:
        run_llama31_en_and_arabic(results, device, dtype)
    if "hanzi_proj" in parts:
        run_hanzi_proj(results, device, dtype)
    if "code_mediation" in parts:
        run_code_mediation(results, device, dtype)

    print("\n[EXP] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
