#!/usr/bin/env python3
"""
Astra High-ROI Targeted Experiments (A, D, E) + Exact Vocabulary Accounting.
  - vocab_accounting:  Exact token counts (|V_B|, |V_D|, |V_sh|, |V_new|, |V_new^active|,
                       BOS/EOS mapping, prose numeric span counts) for all 4 regimes (~10s, CPU/GPU).
  - exp_a_static_audit: Coarser-Merge Protocol-Matched Static Baseline Audit on full 1,319 GSM8K
                       (Piece-Mean, FOCUS, OMP-16 Raw & NormCap, Ridge-64 Raw & NormCap) under
                       EXACT Table 2 Direction 2 full donor-prompt harness (~12 min).
  - exp_d_layer_swap:  Localized Backbone Compensation Layer-Group Swap on Llama-3.2-3B OMP-16
                       5M FP32 (reverts Numeric E_in, Shared E_in, Bottom-7, Middle-14, Top-7,
                       Final Norm+Head independently; measures GSM8K + 40-trace numeric KL, ~16 min).
  - exp_e_truncation:  Cross-Script Truncation Audit & 2x-Cap Inference on Llama-3.1 -> Mistral-32k
                       (Native, Step-0, LOOP-Align on MGSM-th & HumanEval at 1x and 2x token caps, ~24 min).
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    LoopAlignConfig,
    LoopAlignTrainer,
    PrefixTrieTeacher,
    align_base_and_donor_tokens,
    build_base_to_first_donor_map,
    build_token_byte_table,
)
from loop_align.composer import pack_subtoken_table
from loop_align.baselines import focus_initialize_rows, omp_initialize_rows
from experiments.pilot_01_fullswap_and_split import (
    GSM_PROMPT_FMT,
    build_vocab_mapping,
    evaluate_gsm8k,
    extract_gsm8k_gold,
    extract_pred_num,
    get_eos_ids,
    load_decontaminated_corpus,
    load_gsm8k_eval,
    load_multilingual_corpus,
    norm_num,
)
from experiments.acl_benchmarks import (
    BENCH_DIR,
    _extract_python_code,
    _norm_num,
)
from experiments.run_v2_suite import (
    _enable_fp32_student_if_headroom,
    _set_grad_ckpt,
    make_cosine_scheduler,
    resolve_hf_model,
    save_json_atomic,
)


@torch.no_grad()
def ridge_initialize_rows(
    E_base: torch.Tensor,
    W_base: torch.Tensor,
    shared_base_ids: torch.Tensor,
    sub_ids: torch.Tensor,
    sub_lens: torch.Tensor,
    topk: int = 64,
    ridge_lambda: float = 1e-2,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Anchor ridge regression over top-k cosine-nearest shared base rows."""
    device = E_base.device
    E_f = E_base.float()
    W_f = W_base.float()
    sh_ids = shared_base_ids.to(device=device, dtype=torch.long)
    E_sh = E_f[sh_ids]
    W_sh = W_f[sh_ids]
    E_sh_norm = F.normalize(E_sh, dim=-1)

    n_new = sub_ids.shape[0]
    d_model = E_f.shape[1]
    out_E = torch.empty((n_new, d_model), dtype=torch.float32, device=device)
    out_W = torch.empty((n_new, d_model), dtype=torch.float32, device=device)

    pos = torch.arange(sub_ids.shape[1], device=device).unsqueeze(0)
    k_eff = min(int(topk), int(sh_ids.numel()))
    eye_k = torch.eye(k_eff, device=device, dtype=torch.float32).unsqueeze(0)

    for start in range(0, n_new, chunk_size):
        end = min(n_new, start + chunk_size)
        s_id = sub_ids[start:end]
        s_len = sub_lens[start:end]
        mask = (pos < s_len.unsqueeze(1)).unsqueeze(-1).float()
        q = (F.embedding(s_id, E_f) * mask).sum(dim=1) / s_len.unsqueeze(1).float().clamp_min(1.0)
        q_norm = F.normalize(q, dim=-1)
        _, top_idx = torch.topk(q_norm @ E_sh_norm.T, k=k_eff, dim=-1)  # [C, K]
        A = E_sh[top_idx]  # [C, K, d]
        G = torch.bmm(A, A.transpose(1, 2)) + ridge_lambda * eye_k  # [C, K, K]
        rhs = torch.bmm(A, q.unsqueeze(-1))  # [C, K, 1]
        w = torch.linalg.solve(G, rhs).squeeze(-1)  # [C, K]
        out_E[start:end] = torch.einsum("ck,ckd->cd", w, A)
        out_W[start:end] = torch.einsum("ck,ckd->cd", w, W_sh[top_idx])
    return out_E, out_W


def _norm_cap_rows(W_rows: torch.Tensor, med_norm: float) -> torch.Tensor:
    norms = W_rows.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = torch.clamp(med_norm / norms, max=1.0)
    return W_rows * scale


@torch.no_grad()
def evaluate_gsm8k_detailed(
    model,
    tokenizer,
    gsm_items: List[Dict],
    device: torch.device,
    new_set: set,
    num_new_set: set,
    max_new_tokens: int = 384,
    batch_size: int = 64,
    add_special_tokens: bool = True,
    override_eos_ids: Optional[List[int]] = None,
) -> Dict:
    """Exact Table 2 Direction 2 GSM8K harness with full prompt/output new-token & canonicality audit."""
    model.eval()
    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_ids = list(override_eos_ids) if override_eos_ids is not None else get_eos_ids(model, tokenizer)
    eos_set = set(eos_ids)

    prompts = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_items]
    golds = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_items]

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    hits = [0] * len(prompts)
    strict_hits = [0] * len(prompts)

    tot_prompt_toks = 0
    tot_prompt_new = 0
    tot_prompt_num_new = 0
    tot_gen_toks = 0
    tot_gen_new = 0
    tot_gen_num_new = 0
    cap_hits = 0
    canonical_matches = 0

    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        chunk = [prompts[i] for i in idxs]
        enc = tokenizer(
            chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024,
            add_special_tokens=add_special_tokens,
        ).to(device)
        in_len = enc["input_ids"].shape[1]

        # Count real (non-pad) prompt tokens and how many are donor-only new tokens
        for bi in range(len(idxs)):
            am = enc["attention_mask"][bi].tolist()
            ids_b = enc["input_ids"][bi].tolist()
            real_ids = [tid for tid, m in zip(ids_b, am) if m == 1]
            tot_prompt_toks += len(real_ids)
            tot_prompt_new += sum(1 for tid in real_ids if tid in new_set)
            tot_prompt_num_new += sum(1 for tid in real_ids if tid in num_new_set)

        gen_extra = {}
        try:
            if "logits_to_keep" in inspect.signature(model.forward).parameters:
                gen_extra["logits_to_keep"] = 1
        except Exception:
            pass
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                **gen_extra,
            )
        for orig_i, seq in zip(idxs, gen[:, in_len:].tolist()):
            hit_eos = False
            for pi, tid in enumerate(seq):
                if tid in eos_set:
                    seq = seq[:pi]
                    hit_eos = True
                    break
            if (not hit_eos) and len(seq) >= max_new_tokens:
                cap_hits += 1
            tot_gen_toks += len(seq)
            tot_gen_new += sum(1 for tid in seq if tid in new_set)
            tot_gen_num_new += sum(1 for tid in seq if tid in num_new_set)

            txt = tokenizer.decode(seq, skip_special_tokens=True)
            re_enc = tokenizer.encode(txt, add_special_tokens=False)
            if re_enc == seq:
                canonical_matches += 1

            pred, has_hash = extract_pred_num(txt)
            ok = int(pred == golds[orig_i] and golds[orig_i] != "")
            hits[orig_i] = ok
            strict_hits[orig_i] = int(ok and has_hash)

    tokenizer.padding_side = orig_pad
    n = len(prompts)
    return {
        "n": n,
        "acc_pct": round(100.0 * sum(hits) / max(1, n), 2),
        "strict_hash_pct": round(100.0 * sum(strict_hits) / max(1, n), 2),
        "prompt_new_tok_pct": round(100.0 * tot_prompt_new / max(1, tot_prompt_toks), 3),
        "prompt_num_new_tok_pct": round(100.0 * tot_prompt_num_new / max(1, tot_prompt_toks), 3),
        "output_new_tok_pct": round(100.0 * tot_gen_new / max(1, tot_gen_toks), 3),
        "output_num_new_tok_pct": round(100.0 * tot_gen_num_new / max(1, tot_gen_toks), 3),
        "mean_gen_toks": round(tot_gen_toks / max(1, n), 1),
        "cap_hit_pct": round(100.0 * cap_hits / max(1, n), 2),
        "canonical_match_pct": round(100.0 * canonical_matches / max(1, n), 2),
        "hits": hits,
    }


def run_vocab_accounting(args, out_path: Path) -> None:
    from transformers import AutoTokenizer

    pairs = [
        ("finer_split", "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "english", True, 10000),
        ("coarser_merge", "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "english", False, 10000),
        ("mixed_multilingual", "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "multilingual_ar_zh_en", False, 12000),
        ("cross_script", "meta-llama/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "cross_script_ar_th_en", True, 12000),
    ]
    out: Dict = {}
    for name, b_name, d_name, corpus, prose_only, n_docs in pairs:
        b_id = resolve_hf_model(b_name)
        d_id = resolve_hf_model(d_name)
        tok_b = AutoTokenizer.from_pretrained(b_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
        tok_d = AutoTokenizer.from_pretrained(d_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
        b_bytes, d_bytes, sh_d2b, new_ids, _ = build_vocab_mapping(tok_b, tok_d, max_subtokens=12)
        new_set = set(new_ids)
        sh_b_set = set(sh_d2b.values())

        texts = load_multilingual_corpus(corpus, n_docs=min(n_docs, 10000), seed=2028, math_ratio=(0.0 if prose_only else 0.70))
        active_new = set()
        tot_toks = 0
        new_occ = 0
        num_spans = 0
        multi_digit_spans = 0
        for txt in texts:
            d_ids = tok_d.encode(txt, add_special_tokens=False)[:384]
            tot_toks += len(d_ids)
            for tid in d_ids:
                if tid in new_set:
                    active_new.add(tid)
                    new_occ += 1
            for m in re.finditer(r"\d+", txt):
                num_spans += 1
                if len(m.group(0)) >= 2:
                    multi_digit_spans += 1

        rec = {
            "base_vocab": len(tok_b),
            "donor_vocab": len(tok_d),
            "shared_donor_rows": len(sh_d2b),
            "donor_only_new": len(new_ids),
            "base_only_dropped": len(tok_b) - len(sh_b_set),
            "active_new_in_cal": len(active_new),
            "active_new_occ_pct": round(100.0 * new_occ / max(1, tot_toks), 3),
            "cal_docs_audited": len(texts),
            "cal_num_spans_per_doc": round(num_spans / max(1, len(texts)), 2),
            "cal_multidigit_spans_per_doc": round(multi_digit_spans / max(1, len(texts)), 2),
            "base_bos": tok_b.bos_token_id,
            "donor_bos": tok_d.bos_token_id,
            "base_eos": tok_b.eos_token_id,
            "donor_eos": tok_d.eos_token_id,
        }
        out[name] = rec
        print(f"[VocabAccounting {name:18s}] {rec}", flush=True)
    save_json_atomic(out_path, out)


def run_exp_a_static_audit(args, device: torch.device, out_path: Path) -> None:
    """Experiment A (★★★★★): Protocol-matched static initializers on full 1,319 GSM8K (Table 2 Dir 2 harness)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    base_id = resolve_hf_model("Qwen/Qwen2.5-7B-Instruct")
    donor_id = resolve_hf_model("meta-llama/Llama-3.1-8B-Instruct")
    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    _, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(tok_base, tok_donor, max_subtokens=12)
    new_set = set(new_ids)
    num_new_set = {
        d for d in new_ids
        if (s := donor_bytes.get(d, b"").decode("utf-8", errors="ignore")).isascii() and s.isdigit() and len(s) >= 2
    }
    base_has_bos = tok_base.bos_token_id is not None
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    E_b = base_model.get_input_embeddings().weight.detach().float()
    W_b = base_model.get_output_embeddings().weight.detach().float()
    d_model = E_b.shape[1]
    V_d = len(tok_donor)

    sh_d_ids = sorted(shared_d2b.keys())
    sh_b_ids = torch.tensor([shared_d2b[d] for d in sh_d_ids], dtype=torch.long, device=device)
    sh_d_t = torch.tensor(sh_d_ids, dtype=torch.long, device=device)
    new_d_t = torch.tensor(new_ids, dtype=torch.long, device=device)
    sub_ids, sub_lens = pack_subtoken_table(new_subs, max_subtokens=12, pad_id=0, device=device)
    med_e = float(E_b[sh_b_ids].norm(dim=-1).median().item())
    med_w = float(W_b[sh_b_ids].norm(dim=-1).median().item())

    # Precompute static initializers
    print("[Exp A] Computing static initializers (Piece-Mean, FOCUS, OMP-16, Ridge-64)...", flush=True)
    pos = torch.arange(sub_ids.shape[1], device=device).unsqueeze(0)
    mask = (pos < sub_lens.unsqueeze(1)).unsqueeze(-1).float()
    pm_E = (F.embedding(sub_ids, E_b) * mask).sum(1) / sub_lens.unsqueeze(1).float().clamp_min(1.0)
    pm_W = (F.embedding(sub_ids, W_b) * mask).sum(1) / sub_lens.unsqueeze(1).float().clamp_min(1.0)

    focus_E, focus_W = focus_initialize_rows(E_b, W_b, sh_b_ids, sub_ids, sub_lens, topk=64, temperature=0.05)
    omp_E, omp_W = omp_initialize_rows(E_b, W_b, sh_b_ids, sub_ids, sub_lens, n_anchors=16)
    ridge_E, ridge_W = ridge_initialize_rows(E_b, W_b, sh_b_ids, sub_ids, sub_lens, topk=64, ridge_lambda=1e-2)

    arms = [
        ("piece_mean_static", pm_E, pm_W),
        ("focus_static_raw", focus_E, focus_W),
        ("omp16_static_raw", omp_E, omp_W),
        ("omp16_static_normcap", omp_E, _norm_cap_rows(omp_W, med_w)),
        ("ridge64_static_raw", ridge_E, ridge_W),
        ("ridge64_static_normcap", ridge_E, _norm_cap_rows(ridge_W, med_w)),
    ]

    # Swap model embedding/head once to donor size V_d
    in_emb = nn.Embedding(V_d, d_model, device=device, dtype=dtype)
    out_head = nn.Linear(d_model, V_d, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        in_emb.weight.zero_()
        out_head.weight.zero_()
        in_emb.weight[sh_d_t] = E_b[sh_b_ids].to(dtype=dtype)
        out_head.weight[sh_d_t] = W_b[sh_b_ids].to(dtype=dtype)
    base_model.set_input_embeddings(in_emb)
    base_model.set_output_embeddings(out_head)
    base_model.config.vocab_size = V_d

    gsm_items = load_gsm8k_eval(0)  # Full 1,319 official items!
    for arm_name, e_rows, w_rows in arms:
        if arm_name in results and not args.force_rerun:
            print(f"  [SKIP] {arm_name} already saved.", flush=True)
            continue
        t0 = time.time()
        with torch.no_grad():
            in_emb.weight[new_d_t] = e_rows.to(dtype=dtype)
            out_head.weight[new_d_t] = w_rows.to(dtype=dtype)
            wu_max_ratio = float((w_rows.norm(dim=-1) / max(1e-8, med_w)).max().item())
            ein_max_ratio = float((e_rows.norm(dim=-1) / max(1e-8, med_e)).max().item())
        ev = evaluate_gsm8k_detailed(
            base_model, tok_donor, gsm_items, device,
            new_set=new_set, num_new_set=num_new_set,
            max_new_tokens=384, batch_size=args.eval_bs,
            add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only,
        )
        ev["wu_max_norm_ratio"] = round(wu_max_ratio, 3)
        ev["ein_max_norm_ratio"] = round(ein_max_ratio, 3)
        ev["elapsed_sec"] = round(time.time() - t0, 1)
        results[arm_name] = ev
        save_json_atomic(out_path, results)
        print(
            f"  [Exp A {arm_name:24s}] GSM8K={ev['acc_pct']:5.2f}% (str={ev['strict_hash_pct']:5.2f}%) | "
            f"prompt_new={ev['prompt_new_tok_pct']:.2f}% (num={ev['prompt_num_new_tok_pct']:.2f}%) | "
            f"out_new={ev['output_new_tok_pct']:.2f}% (num={ev['output_num_new_tok_pct']:.2f}%) | "
            f"WUmax={wu_max_ratio:.2f}x | toks={ev['mean_gen_toks']} cap={ev['cap_hit_pct']}% | {ev['elapsed_sec']}s",
            flush=True,
        )


def run_exp_d_layer_swap(args, device: torch.device, out_path: Path) -> None:
    """Experiment D (★★★☆☆): Localized Backbone Compensation Layer-Group Swap on Llama-3.2-3B OMP-16 5M FP32."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = resolve_hf_model("meta-llama/Llama-3.2-3B-Instruct")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)

    E_orig = mod.get_input_embeddings().weight.detach().float().clone()
    W_orig = mod.get_output_embeddings().weight.detach().float().clone()
    Vb, d_model = E_orig.shape
    Vlim = min(Vb, len(tok))
    tok_bytes = build_token_byte_table(tok, vocab_size=Vlim)
    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := tok_bytes[tid].decode("utf-8", errors="ignore")) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    num_set = set(num_ids)
    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    sd_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digit_sub_lists = [[sd_ids[int(ch)] for ch in tok_bytes[tid].decode("ascii")] for tid in num_ids]
    sub_ids, sub_lens = pack_subtoken_table(digit_sub_lists, max_subtokens=4, pad_id=0, device=device)
    sh_non_num = torch.tensor([i for i in range(Vb) if i not in num_set], dtype=torch.long, device=device)

    # Untie so E_in numeric rows are corrupted by OMP-16 while W_U remains intact (exact match to Table 14C!)
    in_emb = nn.Embedding(Vb, d_model, device=device, dtype=torch.float32)
    out_head = nn.Linear(d_model, Vb, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        in_emb.weight.copy_(E_orig)
        out_head.weight.copy_(W_orig)
        omp_e, _ = omp_initialize_rows(E_orig, W_orig, sh_non_num, sub_ids, sub_lens, n_anchors=16)
        in_emb.weight[num_tid_t] = omp_e
    mod.set_input_embeddings(in_emb)
    mod.set_output_embeddings(out_head)
    if hasattr(mod.config, "tie_word_embeddings"):
        mod.config.tie_word_embeddings = False

    # Prepare 40 reference numeric traces for exact next-token KL audit (native model vs swapped model)
    gsm_full = load_gsm8k_eval(0)
    gsm_250 = gsm_full[:250]
    cal_texts = load_decontaminated_corpus(n_docs=18000, seed=2028, math_ratio=0.70)
    eos_tok = tok.eos_token_id if tok.eos_token_id is not None else 0
    chunks: List[List[int]] = []
    buf: List[int] = []
    for txt in cal_texts:
        ids = tok.encode(txt, add_special_tokens=False)
        buf.extend(ids + [eos_tok])
        while len(buf) >= 513:
            chunks.append(buf[:513])
            buf = buf[513:]
    random.Random(2028).shuffle(chunks)

    # Build 40 KL probe sequences containing numeric tokens, record native probs before training
    kl_seqs = [torch.tensor(ch[:256], dtype=torch.long) for ch in chunks[:40]]
    # Native reference model probs on kl_seqs (temporarily restore E_orig[num_ids])
    with torch.no_grad():
        in_emb.weight[num_tid_t] = E_orig[num_tid_t]
        ref_log_probs = []
        for sq in kl_seqs:
            inp = sq.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = mod(input_ids=inp, use_cache=False).logits[0].float()
            ref_log_probs.append(F.log_softmax(lg, dim=-1).cpu())
        # Restore OMP-16 collided rows
        in_emb.weight[num_tid_t] = omp_e

    # Snapshot step-0 state on CPU (FP32)
    init_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    # Train 5.0M tokens FP32 unfrozen (1220 steps * 8 * 512 = 4.997M tok, lr=2e-5)
    print("[Exp D] Training Llama-3.2-3B OMP-16 5.0M tokens FP32 unfrozen...", flush=True)
    t0 = time.time()
    mod.gradient_checkpointing_enable()
    for p in mod.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(mod.parameters(), lr=2e-5, weight_decay=0.01, foreach=False)
    sched = make_cosine_scheduler(opt, 1220)
    mod.train()
    ptr = 40
    for step in range(1, 1221):
        batch = [chunks[(ptr + j) % len(chunks)] for j in range(8)]
        ptr += 8
        tok_t = torch.tensor(batch, dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = mod(input_ids=tok_t[:, :-1], use_cache=False).logits
        loss = F.cross_entropy(lg.float().reshape(-1, Vb), tok_t[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 305, 610, 915, 1220):
            print(f"  [Exp D step {step:4d}/1220] ce={loss.item():.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    mod.gradient_checkpointing_disable()
    del opt
    torch.cuda.empty_cache()

    trained_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    n_layers = len(mod.model.layers)  # 28 on Llama-3.2-3B

    @torch.no_grad()
    def _eval_kl() -> float:
        mod.eval()
        kls = []
        for sq, lp_ref in zip(kl_seqs, ref_log_probs):
            inp = sq.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = mod(input_ids=inp, use_cache=False).logits[0].float()
            lp_cur = F.log_softmax(lg, dim=-1).cpu()
            # Measure KL right after numeric input tokens!
            m_num = torch.tensor([int(x) in num_set for x in sq.tolist()], dtype=torch.bool)
            if m_num.any():
                p_ref = lp_ref[m_num].exp()
                kl_pos = (p_ref * (lp_ref[m_num] - lp_cur[m_num])).sum(dim=-1)
                kls.append(float(kl_pos.mean().item()))
        return round(sum(kls) / max(1, len(kls)), 5)

    def _apply_swap(mode: str) -> None:
        sd = {k: v.clone() for k, v in trained_state.items()}
        if mode == "step0_omp16":
            sd = {k: v.clone() for k, v in init_state.items()}
        elif mode == "trained_full":
            pass
        elif mode == "revert_num_ein_only":
            sd["model.embed_tokens.weight"][num_ids] = init_state["model.embed_tokens.weight"][num_ids]
        elif mode == "revert_shared_ein":
            sh_mask = torch.ones(Vb, dtype=torch.bool)
            sh_mask[num_ids] = False
            sd["model.embed_tokens.weight"][sh_mask] = init_state["model.embed_tokens.weight"][sh_mask]
        elif mode == "revert_bottom_L0_6":
            for k in list(sd.keys()):
                if any(k.startswith(f"model.layers.{li}.") for li in range(0, 7)):
                    sd[k] = init_state[k]
        elif mode == "revert_middle_L7_20":
            for k in list(sd.keys()):
                if any(k.startswith(f"model.layers.{li}.") for li in range(7, 21)):
                    sd[k] = init_state[k]
        elif mode == "revert_top_L21_27":
            for k in list(sd.keys()):
                if any(k.startswith(f"model.layers.{li}.") for li in range(21, n_layers)):
                    sd[k] = init_state[k]
        elif mode == "revert_norm_and_head":
            for k in list(sd.keys()):
                if k.startswith("model.norm.") or k.startswith("lm_head."):
                    sd[k] = init_state[k]
        elif mode == "init_body_trained_num_ein":
            sd = {k: v.clone() for k, v in init_state.items()}
            sd["model.embed_tokens.weight"][num_ids] = trained_state["model.embed_tokens.weight"][num_ids]
        mod.load_state_dict(sd, strict=True)

    swap_modes = [
        "step0_omp16",
        "trained_full",
        "revert_num_ein_only",
        "revert_shared_ein",
        "revert_bottom_L0_6",
        "revert_middle_L7_20",
        "revert_top_L21_27",
        "revert_norm_and_head",
        "init_body_trained_num_ein",
    ]
    out: Dict = {"n_layers": n_layers, "swaps": {}}
    for sm in swap_modes:
        _apply_swap(sm)
        ev_full = evaluate_gsm8k(mod, tok, gsm_full, device, tracked_token_set=num_set, batch_size=args.eval_bs)
        h250 = ev_full["hits"][:250]
        acc250 = round(100.0 * sum(h250) / len(h250), 2)
        kl_val = _eval_kl()
        out["swaps"][sm] = {
            "gsm8k_full_1319": ev_full["acc_pct"],
            "gsm8k_strict_1319": ev_full["strict_hash_pct"],
            "gsm8k_slice_250": acc250,
            "numeric_pos_kl": kl_val,
            "hits": ev_full["hits"],
        }
        save_json_atomic(out_path, out)
        print(f"  [Exp D {sm:26s}] Full1319={ev_full['acc_pct']:5.2f}% | Slice250={acc250:5.2f}% | NumKL={kl_val:.4f}", flush=True)


@torch.no_grad()
def _eval_truncation_pair(model, tokenizer, device: torch.device, batch_size: int, **gen_kw) -> Dict:
    """Evaluate MGSM-th (250) and HumanEval (164) at BOTH 1x and 2x token caps with exact truncation stats."""
    model.eval()
    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    override_eos_ids = gen_kw.get("override_eos_ids")
    prepend_bos_id = gen_kw.get("prepend_bos_id")
    add_sp = gen_kw.get("add_special_tokens", True)
    eos_ids = list(override_eos_ids) if override_eos_ids is not None else (
        [int(tokenizer.eos_token_id)] if isinstance(tokenizer.eos_token_id, int) else [int(x) for x in (tokenizer.eos_token_id or [])]
    )
    eos_set = set(eos_ids)

    def _run_gen(prompts: List[str], max_new: int) -> Tuple[List[str], Dict]:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        texts = [""] * len(prompts)
        tot_toks = 0
        tot_chars = 0
        tot_bytes = 0
        cap_hits = 0
        eos_hits = 0
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            chunk = [prompts[i] for i in idxs]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=add_sp).to(device)
            if prepend_bos_id is not None:
                b_sz = enc["input_ids"].shape[0]
                enc["input_ids"] = torch.cat([torch.full((b_sz, 1), int(prepend_bos_id), dtype=torch.long, device=device), enc["input_ids"]], dim=1)
                enc["attention_mask"] = torch.cat([torch.ones((b_sz, 1), dtype=enc["attention_mask"].dtype, device=device), enc["attention_mask"]], dim=1)
            in_len = enc["input_ids"].shape[1]
            gen_extra = {}
            try:
                if "logits_to_keep" in inspect.signature(model.forward).parameters:
                    gen_extra["logits_to_keep"] = 1
            except Exception:
                pass
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                gen = model.generate(
                    **enc, max_new_tokens=max_new, do_sample=False,
                    eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id, **gen_extra,
                )
            for orig_i, seq in zip(idxs, gen[:, in_len:].tolist()):
                hit_eos = False
                for pi, tid in enumerate(seq):
                    if tid in eos_set:
                        seq = seq[:pi]
                        hit_eos = True
                        break
                if hit_eos:
                    eos_hits += 1
                elif len(seq) >= max_new:
                    cap_hits += 1
                txt = tokenizer.decode(seq, skip_special_tokens=True)
                texts[orig_i] = txt
                tot_toks += len(seq)
                tot_chars += len(txt)
                tot_bytes += len(txt.encode("utf-8"))
        n = max(1, len(prompts))
        stats = {
            "max_new_tokens": max_new,
            "mean_gen_toks": round(tot_toks / n, 1),
            "cap_hit_pct": round(100.0 * cap_hits / n, 2),
            "eos_pct": round(100.0 * eos_hits / n, 2),
            "mean_chars": round(tot_chars / n, 1),
            "mean_bytes": round(tot_bytes / n, 1),
            "toks_per_char": round(tot_toks / max(1, tot_chars), 3),
        }
        return texts, stats

    out: Dict = {}
    # 1. MGSM-th at 1x (320) and 2x (640)
    th_items = json.loads((BENCH_DIR / "mgsm_th_250.json").read_text(encoding="utf-8"))
    th_prompts = [f"โจทย์: {it['question']}\nจงแสดงวิธีทำทีละขั้นตอนและสรุปคำตอบสุดท้ายในรูปแบบ '#### <ตัวเลข>'\nวิธีทำ:" for it in th_items]
    th_golds = [_norm_num(it["answer_number"]) for it in th_items]
    for cap_tag, cap_val in [("1x_320", 320), ("2x_640", 640)]:
        texts, st = _run_gen(th_prompts, cap_val)
        hits = []
        for txt, gold in zip(texts, th_golds):
            m = re.search(r"####\s*([^\n]+)", txt)
            pred = _norm_num(m.group(1)) if m else _norm_num(txt)
            hits.append(int(pred == gold and gold != ""))
        st["acc_pct"] = round(100.0 * sum(hits) / len(hits), 2)
        st["hits"] = hits
        out[f"mgsm_th_{cap_tag}"] = st

    # 2. HumanEval at 1x (256) and 2x (512)
    he_items = json.loads((BENCH_DIR / "humaneval_164.json").read_text(encoding="utf-8"))
    he_prompts = [it["prompt"] for it in he_items]
    for cap_tag, cap_val in [("1x_256", 256), ("2x_512", 512)]:
        comps, st = _run_gen(he_prompts, cap_val)
        hits = []
        for it, comp in zip(he_items, comps):
            full_code = _extract_python_code(it["prompt"], comp) + "\n" + it["test"] + f"\ncheck({it['entry_point']})\n"
            ok = 0
            tf_path = ""
            try:
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                    tf.write(full_code)
                    tf_path = tf.name
                proc = subprocess.run([sys.executable, tf_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
                ok = int(proc.returncode == 0)
            except Exception:
                ok = 0
            finally:
                if tf_path:
                    Path(tf_path).unlink(missing_ok=True)
            hits.append(ok)
        st["pass1_pct"] = round(100.0 * sum(hits) / len(hits), 2)
        st["hits"] = hits
        out[f"humaneval_{cap_tag}"] = st

    tokenizer.padding_side = orig_pad
    return out


def run_exp_e_truncation(args, device: torch.device, out_path: Path) -> None:
    """Experiment E (★★★☆☆): Cross-Script Truncation Audit & 2x-Cap Inference on Llama-3.1 -> Mistral-32k."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    base_id = resolve_hf_model("meta-llama/Llama-3.1-8B-Instruct")
    donor_id = resolve_hf_model("mistralai/Mistral-7B-Instruct-v0.3")
    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(tok_base, tok_donor, max_subtokens=12)
    new_set = set(new_ids)
    base_has_bos = tok_base.bos_token_id is not None
    donor_bos_slot = (
        int(tok_donor.bos_token_id) if (base_has_bos and tok_donor.bos_token_id is not None)
        else next((int(d) for d, b in shared_d2b.items() if base_has_bos and b == int(tok_base.bos_token_id)), None)
    )
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None
    eval_prepend_bos = donor_bos_slot if (base_has_bos and tok_donor.bos_token_id is None) else None
    eval_add_sp = base_has_bos and (tok_donor.bos_token_id is not None)

    donor_surf_to_id = {}
    for d_tid, d_b in donor_bytes.items():
        if d_b and d_b not in donor_surf_to_id:
            donor_surf_to_id[d_b] = int(d_tid)
    sp_anchor_ids = tok_donor.encode("a", add_special_tokens=False)

    def _first_donor_id(rem: bytes) -> Optional[int]:
        if rem in donor_surf_to_id:
            return donor_surf_to_id[rem]
        try:
            ids = tok_donor.encode("a" + rem.decode("utf-8"), add_special_tokens=False)
            if len(ids) > len(sp_anchor_ids) and ids[: len(sp_anchor_ids)] == sp_anchor_ids:
                return int(ids[len(sp_anchor_ids)])
        except UnicodeDecodeError:
            pass
        return donor_surf_to_id.get(rem[:1])

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    if "native" not in results:
        results["native"] = _eval_truncation_pair(teacher, tok_base, device, args.eval_bs, add_special_tokens=base_has_bos)
        save_json_atomic(out_path, results)
        print("[Exp E Native]", {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in results["native"].items()}, flush=True)

    student = copy.deepcopy(teacher)
    cfg = LoopAlignConfig(
        stage2_lr=2e-5, stage2_unfreeze_top_k_layers=2, stage2_unfreeze_embeddings=True,
        stage2_split_kl_weight=1.0, stage2_sync_kl_weight=1.0, stage2_use_shared_sync_kl=False,
        stage2_ce_weight=0.0, topk_kl=256, use_bf16_backbone=(device.type == "cuda"),
    )
    trainer = LoopAlignTrainer(
        base_model=teacher, donor_vocab_size=len(tok_donor), shared_donor_to_base=shared_d2b,
        new_donor_ids=new_ids, new_donor_subtokens=new_subs, cfg=cfg, device=device,
    )
    student = trainer.install_materialized_tables(student)

    if "step0" not in results:
        results["step0"] = _eval_truncation_pair(
            student, tok_donor, device, args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
        )
        save_json_atomic(out_path, results)
        print("[Exp E Step-0]", {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in results["step0"].items()}, flush=True)

    if "loop_align" not in results:
        prefix_teacher = PrefixTrieTeacher(base_bytes, _first_donor_id, len(tok_donor))
        b2d_map = build_base_to_first_donor_map(
            base_vocab_size=teacher.get_output_embeddings().weight.shape[0],
            base_bytes=base_bytes, shared_donor_to_base=shared_d2b,
            donor_encode_first_id=_first_donor_id, donor_vocab_size=len(tok_donor), device=device,
        )
        cal_texts = load_multilingual_corpus("cross_script_ar_th_en", n_docs=10000, seed=42, math_ratio=0.0)
        aligned_pool: List[ByteAlignmentResult] = []
        for txt in cal_texts:
            b_ids = tok_base.encode(" " + txt, add_special_tokens=base_has_bos)[:384]
            d_raw = tok_donor.encode(txt, add_special_tokens=False)
            d_ids = ([donor_bos_slot] + d_raw)[:384] if (base_has_bos and donor_bos_slot is not None) else d_raw[:384]
            if len(d_ids) < 16:
                continue
            aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
            if aln.split_targets:
                aligned_pool.append(aln)
        rng = random.Random(42)
        use_fp32 = _enable_fp32_student_if_headroom(student, device, full_backbone=False)
        opt = trainer.prepare_stage2_optimizer(student)
        _set_grad_ckpt(student, True if use_fp32 else False)
        sched = make_cosine_scheduler(opt, 1600)
        t0 = time.time()
        for step in range(1, 1601):
            batch = [rng.choice(aligned_pool) for _ in range(4)]
            stats = trainer.stage2_pure_distill_step(student, opt, batch, prefix_teacher, b2d_map)
            sched.step()
            if step in (1, 400, 800, 1200, 1600):
                print(
                    f"  [Exp E LOOP-Align {step:4d}/1600] sp_kl={stats['split_prefix_kl']:.3f} "
                    f"sync_kl={stats['sync_proj_kl']:.3f} {time.time()-t0:.0f}s",
                    flush=True,
                )
        _set_grad_ckpt(student, False)
        del opt
        torch.cuda.empty_cache()
        student.to(dtype=dtype)
        results["loop_align"] = _eval_truncation_pair(
            student, tok_donor, device, args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
        )
        save_json_atomic(out_path, results)
        print("[Exp E LOOP-Align]", {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in results["loop_align"].items()}, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["vocab_accounting", "exp_a_static_audit", "exp_d_layer_swap", "exp_e_truncation"], required=True)
    p.add_argument("--eval-bs", type=int, default=64)
    p.add_argument("--force-rerun", action="store_true")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "vocab_accounting":
        run_vocab_accounting(args, out_path)
    elif args.task == "exp_a_static_audit":
        run_exp_a_static_audit(args, device, out_path)
    elif args.task == "exp_d_layer_swap":
        run_exp_d_layer_swap(args, device, out_path)
    elif args.task == "exp_e_truncation":
        run_exp_e_truncation(args, device, out_path)


if __name__ == "__main__":
    main()
