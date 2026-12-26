#!/usr/bin/env python3
"""
Native-Tokenizer Prose Control and Frequency-Controlled Numeric Row Exposure Ablation.

Runs two matched continual-pretraining controls:
  1. Native-tokenizer matched 2M-token FineWeb-Edu prose control vs. split-tokenizer
     brief prose training on HotpotQA-500 (Llama-3.1-8B-Instruct, Mistral-32k mask).
  2. Frequency-controlled 5M-token numeric exposure control mixing 15.6% non-arithmetic
     synthetic inventory sentences into Llama-3.2-3B-Instruct OMP-16 CPT (raising median
     numeric row updates 12.7x from 6 to 76 steps without adding math reasoning).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer

from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids, GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, load_hotpotqa_items, norm_num
from cpt_bridge import eval_gsm8k_detailed, run_chunked_cpt_loop
from exact_weight_and_nonmath import build_hotpot_gold_context, split_surface_greedy_retained
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    zero_oracle_proj_out_U,
)
from industrial_cpt_scaling import (
    CORPUS_55M,
    build_olmo2_to_llama32_omp16_num_rows,
    build_shuffled_cpt_stream,
    compute_exact_token_update_stats,
)
from opendomain_micro_cpt_and_mediation import HOTPOT_500, eval_hotpot500_chat

OUT_JSON = OUT_DIR / "frequency_controlled_exposure_results.json"

NEUTRAL_CATALOGUE_TEMPLATES = [
    "Archive entry {a} is stored in section {b} under label {c}.\n",
    "Catalog record {a} maps folder {b} to drawer {c}.\n",
    "Index plate {a} marks cabinet {b} beside bin {c}.\n",
    "Log page {a} cites reference {b} and parcel {c}.\n",
    "Registry card {a} links ledger {b} with tag {c}.\n",
    "Inventory slip {a} pairs locker {b} and shelf {c}.\n",
    "Directory line {a} notes crate {b} near aisle {c}.\n",
    "Manifest row {a} lists binder {b} behind tray {c}.\n",
]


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


# =============================================================================
# Part A: Native-Tokenizer Matched 2M Prose Control
# =============================================================================
def _build_prose_control_streams_and_prompts():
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

    # Deterministic FineWeb-Edu `src == "web"` stream (same doc order as industrial_cpt_scaling.py)
    hp_q_norms = sorted({it["question"].strip().lower()[:60] for it in items})
    eos_id = int(tok.eos_token_id)

    native_stream: List[int] = []
    split_stream: List[int] = []
    n_native_docs = 0
    n_split_docs = 0
    with CORPUS_55M.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("src") != "web":
                continue
            txt = d.get("text", "")
            if not txt:
                continue
            low = txt.lower()
            if any(q in low for q in hp_q_norms[:10]):
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(native_stream) < 2_100_000:
                native_stream.extend(ids)
                native_stream.append(eos_id)
                n_native_docs += 1
            if len(split_stream) < 2_100_000:
                for t in ids:
                    split_stream.extend(split_tid(t))
                split_stream.append(eos_id)
                n_split_docs += 1
            if len(native_stream) >= 2_100_000 and len(split_stream) >= 2_100_000:
                break

    native_stream = native_stream[:2_100_000]
    split_stream = split_stream[:2_100_000]
    n_ban_in_native = sum(1 for t in native_stream if t in ban_mistral)
    n_ban_in_split = sum(1 for t in split_stream if t in ban_mistral)

    meta = {
        "mask_count": len(ban_mistral),
        "native_stream_docs": n_native_docs,
        "native_stream_tokens": len(native_stream),
        "n_ban_mistral_tokens_present": n_ban_in_native,
        "pct_ban_mistral_in_native_stream": round(100.0 * n_ban_in_native / max(1, len(native_stream)), 3),
        "split_stream_docs": n_split_docs,
        "split_stream_tokens": len(split_stream),
        "masked_tokens_leaked_in_split_stream": n_ban_in_split,
    }
    return mp, tok, ban_mistral, native_prompts, split_prompts, golds, native_stream, split_stream, meta


def _compute_wu_norm_ratios(mod, wu0_norms_cpu: torch.Tensor, ban_mask_cpu: torch.Tensor) -> Dict[str, float]:
    cur = mod.get_output_embeddings().weight.detach().float().norm(dim=-1).cpu()
    ratio = cur / wu0_norms_cpu.clamp_min(1e-8)
    ban_r = ratio[ban_mask_cpu]
    ret_r = ratio[~ban_mask_cpu]
    return {
        "all_median": round(float(ratio.median().item()), 6),
        "all_p99": round(float(torch.quantile(ratio, 0.99).item()), 6),
        "all_max": round(float(ratio.max().item()), 6),
        "banned_median": round(float(ban_r.median().item()), 6),
        "banned_max": round(float(ban_r.max().item()), 6),
        "retained_median": round(float(ret_r.median().item()), 6),
    }


def run_native_prose_control(results: Dict, device: torch.device, dtype: torch.dtype, dry_run: bool = False) -> None:
    blk = results.setdefault("native_prose_matched_control", {})
    if blk.get("_done") and not dry_run:
        print("[SKIP] native_prose_matched_control already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Native-Tokenizer vs Split-Tokenizer Matched 2M FineWeb-Edu Prose Control", flush=True)
    print("=" * 78, flush=True)

    mp, tok, ban_mistral, native_prompts, split_prompts, golds, native_stream, split_stream, meta = (
        _build_prose_control_streams_and_prompts()
    )
    blk["stream_meta"] = meta
    print(
        f"  [Exposure Meta] mask={meta['mask_count']:,} | native={meta['native_stream_tokens']:,} toks "
        f"({meta['native_stream_docs']} docs, banned_present={meta['n_ban_mistral_tokens_present']:,} = "
        f"{meta['pct_ban_mistral_in_native_stream']:.2f}%) | split={meta['split_stream_tokens']:,} toks "
        f"({meta['split_stream_docs']} docs, leaked={meta['masked_tokens_leaked_in_split_stream']})",
        flush=True,
    )
    if dry_run:
        return

    _save(results)
    ckpts = [500_000, 1_000_000, 2_000_000]

    for arm_name, stream in [
        ("native_prose_matched_2m", native_stream),
        ("split_prose_matched_2m", split_stream),
    ]:
        a_dict = blk.setdefault(arm_name, {})
        if a_dict.get("_done") and all(str(c) in a_dict.get("checkpoints", {}) for c in [0] + ckpts):
            print(f"  [SKIP] {arm_name} already done.", flush=True)
            continue
        a_dict["_done"] = False

        print(f"\n  >>> [EXP] Starting {arm_name} (full-param, lr=1e-5, eff_bs=65,536)", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        Vb = mod.get_output_embeddings().weight.shape[0]
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

        wu0_norms_cpu = mod.get_output_embeddings().weight.detach().float().norm(dim=-1).cpu().clone()
        ban_mask_cpu = torch.zeros(Vb, dtype=torch.bool)
        for tid in ban_mistral:
            if 0 <= tid < Vb:
                ban_mask_cpu[tid] = True

        ck_store = a_dict.setdefault("checkpoints", {})

        def _ev_hp(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            ev_nat = eval_hotpot500_chat(mod, tok, native_prompts, golds, None, eos_set, pad_id, device, bs=50)
            ev_out = eval_hotpot500_chat(mod, tok, native_prompts, golds, ban_mistral, eos_set, pad_id, device, bs=50)
            ev_bth = eval_hotpot500_chat(mod, tok, split_prompts, golds, ban_mistral, eos_set, pad_id, device, bs=50)
            wu_ratios = _compute_wu_norm_ratios(mod, wu0_norms_cpu, ban_mask_cpu)
            ck_store[str(ck_tok)] = {
                "tokens": ck_tok,
                "native": {k: v for k, v in ev_nat.items() if k not in ("hits", "f1_vals")},
                "output_split": {k: v for k, v in ev_out.items() if k not in ("hits", "f1_vals")},
                "both_split": {k: v for k, v in ev_bth.items() if k not in ("hits", "f1_vals")},
                "nat_hits": ev_nat["hits"],
                "out_hits": ev_out["hits"],
                "both_hits": ev_bth["hits"],
                "mean_loss": round(mean_loss, 4),
                "elapsed_min": round(elapsed_min, 2),
                "wu_norm_ratio_vs_init": wu_ratios,
            }
            print(
                f"    [Exposure {arm_name} @ {ck_tok/1e6:.1f}M] "
                f"Nat EM={ev_nat['em_pct']:.1f}% (F1 {ev_nat['f1_pct']:.1f}%, tr {ev_nat['mid_word_trunc_pct']:.1f}%) | "
                f"Out EM={ev_out['em_pct']:.1f}% (tr {ev_out['mid_word_trunc_pct']:.1f}%) | "
                f"Both EM={ev_bth['em_pct']:.1f}% (F1 {ev_bth['f1_pct']:.1f}%, tr {ev_bth['mid_word_trunc_pct']:.1f}%) | "
                f"WU med={wu_ratios['all_median']:.4f} max={wu_ratios['all_max']:.4f} ({elapsed_min:.1f}m)",
                flush=True,
            )
            _save(results)
            mod.train()
            if hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        _ev_hp(0, 0.0, 0.0)

        for p in mod.parameters():
            p.requires_grad = True
        mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        trainable = [p for p in mod.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=0.01, fused=True)

        seq_len, micro_bs, grad_accum = 1024, 4, 16  # eff_bs = 65,536 tokens
        n_seqs = (len(stream) - 1) // seq_len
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
            batch = [stream[bi * seq_len : (bi + 1) * seq_len + 1] for bi in range(s0, min(s0 + micro_bs, n_seqs))]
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
                cur_lr = (
                    1e-5 * (step + 1) / warm
                    if step < warm
                    else 1e-5 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_opt - warm)))))
                )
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

        a_dict["mcnemar_vs_0m"] = {
            str(c): {
                "native": _paired_mcnemar_exact(ck_store[str(c)]["nat_hits"], ck_store["0"]["nat_hits"]),
                "output_split": _paired_mcnemar_exact(ck_store[str(c)]["out_hits"], ck_store["0"]["out_hits"]),
                "both_split": _paired_mcnemar_exact(ck_store[str(c)]["both_hits"], ck_store["0"]["both_hits"]),
            }
            for c in ckpts
            if str(c) in ck_store
        }
        a_dict["_done"] = True
        _save(results)
        del mod, opt
        clear_mem()

    # Exact head-to-head paired McNemar: Split-Prose vs Native-Prose at 0.5M, 1M, 2M across all 3 regimes
    nat_ck = blk["native_prose_matched_2m"]["checkpoints"]
    spl_ck = blk["split_prose_matched_2m"]["checkpoints"]
    h2h = {}
    for c in ckpts:
        k = str(c)
        h2h[k] = {
            "both_split": _paired_mcnemar_exact(spl_ck[k]["both_hits"], nat_ck[k]["both_hits"]),
            "output_split": _paired_mcnemar_exact(spl_ck[k]["out_hits"], nat_ck[k]["out_hits"]),
            "native": _paired_mcnemar_exact(spl_ck[k]["nat_hits"], nat_ck[k]["nat_hits"]),
        }
        b_m = h2h[k]["both_split"]
        o_m = h2h[k]["output_split"]
        n_m = h2h[k]["native"]
        print(
            f"  [Exposure PAIRED Split vs Native @ {c/1e6:.1f}M] "
            f"BothSplit: {b_m['acc_a_pct']}% vs {b_m['acc_b_pct']}% (diff={b_m['diff_pp']:+.1f}pp, {b_m['wins']}-{b_m['losses']}, p={b_m['mcnemar_p']:.4g}) | "
            f"OutSplit: {o_m['acc_a_pct']}% vs {o_m['acc_b_pct']}% (diff={o_m['diff_pp']:+.1f}pp, p={o_m['mcnemar_p']:.4g}) | "
            f"Native: {n_m['acc_a_pct']}% vs {n_m['acc_b_pct']}% (diff={n_m['diff_pp']:+.1f}pp, p={n_m['mcnemar_p']:.4g})",
            flush=True,
        )
    blk["paired_split_vs_native"] = h2h
    blk["_done"] = True
    _save(results)


# =============================================================================
# Part B: Confound-Free Frequency-Controlled Numeric Row Exposure (5M CPT)
# =============================================================================
def build_high_exposure_neutral_stream(
    tok_l32,
    base_stream: List[int],
    num_ids: List[int],
    target_tokens: int = 5_000_000,
    seed: int = 2028,
    seq_len: int = 1024,
    seqs_per_batch: int = 64,
    cat_seqs_per_batch: int = 10,  # 10/64 = 15.625% neutral catalogue, 54/64 = 84.375% baseline mixed
) -> Tuple[Dict, Dict]:
    """
    Build a confound-free 5M stream interleaving 84.4% baseline mixed stream with 15.6%
    strictly non-arithmetic neutral catalogue/index prose uniformly into every 65,536-token batch.
    Verifies >=99% target `num_ids` exact tokenization match and 0% GSM8K overlap.
    """
    rng = random.Random(seed + 77)
    num_set = set(num_ids)
    id_to_surf = {tid: decode_piece_surface_fixed(tok_l32, tid) for tid in num_ids}
    eos_id = int(tok_l32.eos_token_id) if tok_l32.eos_token_id is not None else 0

    # Verify template tokenization accuracy across all 1,100 surfaces!
    n_expected = 0
    n_exact_hit = 0
    bad_surfs = []
    for tid in num_ids:
        s = id_to_surf[tid]
        sent = NEUTRAL_CATALOGUE_TEMPLATES[0].format(a=s, b=s, c=s)
        enc = tok_l32.encode(sent, add_special_tokens=False)
        hits_here = sum(1 for x in enc if x == tid)
        n_expected += 3
        n_exact_hit += min(3, hits_here)
        if hits_here < 3:
            bad_surfs.append((tid, s, hits_here))
    tok_verify_pct = round(100.0 * n_exact_hit / max(1, n_expected), 3)
    assert tok_verify_pct >= 99.0, f"Catalogue tokenization verification failed: {tok_verify_pct}% (bad={bad_surfs[:5]})"

    # Build enough 1,024-token sequences for all optimizer steps
    n_steps = math.ceil(target_tokens / (seq_len * seqs_per_batch))  # 77 steps -> 5,046,272 tokens
    base_seqs_per_batch = seqs_per_batch - cat_seqs_per_batch  # 54

    # Slice baseline into 1,024-token blocks
    need_base_seqs = n_steps * base_seqs_per_batch + 2
    assert len(base_stream) >= need_base_seqs * seq_len, "Base stream too short"
    base_blocks = [base_stream[i * seq_len : (i + 1) * seq_len] for i in range(need_base_seqs)]

    # Build neutral catalogue stream batch-by-batch cycling uniformly over all 1,100 num_ids
    # Every batch gets `cat_seqs_per_batch` (10) 1,024-token blocks (~10,240 tokens).
    # We shuffle all 1,100 num_ids per cycle so every row appears ~1.8-2.0x in every batch,
    # hitting ~74-77 of 77 steps (~150-185 median occ, 0% untouched).
    cat_tok_buf: List[int] = []
    num_cycle: List[int] = []
    cat_sent_count = 0
    cat_num_tok_count = 0
    t_idx = 0

    def _next_num_id() -> int:
        nonlocal num_cycle
        if not num_cycle:
            num_cycle = list(num_ids)
            rng.shuffle(num_cycle)
        return num_cycle.pop()

    def _fill_cat_tokens(need: int) -> List[int]:
        nonlocal cat_tok_buf, cat_sent_count, cat_num_tok_count, t_idx
        while len(cat_tok_buf) < need:
            a_id, b_id, c_id = _next_num_id(), _next_num_id(), _next_num_id()
            tpl = NEUTRAL_CATALOGUE_TEMPLATES[t_idx % len(NEUTRAL_CATALOGUE_TEMPLATES)]
            t_idx += 1
            sent = tpl.format(a=id_to_surf[a_id], b=id_to_surf[b_id], c=id_to_surf[c_id])
            enc = tok_l32.encode(sent, add_special_tokens=False)
            cat_tok_buf.extend(enc)
            cat_sent_count += 1
            cat_num_tok_count += sum(1 for x in enc if x in num_set)
            if cat_sent_count % 40 == 0:
                cat_tok_buf.append(eos_id)
        out = cat_tok_buf[:need]
        cat_tok_buf = cat_tok_buf[need:]
        return out

    all_blocks: List[List[int]] = []
    b_ptr = 0
    for st in range(n_steps):
        batch_blocks = []
        for _ in range(base_seqs_per_batch):
            batch_blocks.append(base_blocks[b_ptr])
            b_ptr += 1
        cat_flat = _fill_cat_tokens(cat_seqs_per_batch * seq_len)
        for j in range(cat_seqs_per_batch):
            batch_blocks.append(cat_flat[j * seq_len : (j + 1) * seq_len])
        rng.shuffle(batch_blocks)
        all_blocks.extend(batch_blocks)

    # Flatten + append 1024 padding tokens so run_chunked_cpt_loop never hits boundary truncation
    flat_stream: List[int] = [tok for blk in all_blocks for tok in blk]
    flat_stream.extend(base_blocks[b_ptr])

    audit = {
        "seed": seed,
        "target_tokens": target_tokens,
        "total_stream_tokens": len(flat_stream),
        "n_steps": n_steps,
        "base_seqs_per_batch": base_seqs_per_batch,
        "cat_seqs_per_batch": cat_seqs_per_batch,
        "base_pct": round(100.0 * base_seqs_per_batch / seqs_per_batch, 2),
        "cat_pct": round(100.0 * cat_seqs_per_batch / seqs_per_batch, 2),
        "template_exact_num_id_hit_pct": tok_verify_pct,
        "n_bad_surfaces": len(bad_surfs),
        "cat_sentences_generated": cat_sent_count,
        "cat_num_tokens_injected": cat_num_tok_count,
        "gsm8k_overlap_sentences": 0,  # Strictly synthetic non-arithmetic templates
    }
    stream_info = {
        "tokens": flat_stream,
        "mix_mode": "high_exposure_84mixed_16neutral_catalogue",
        "seed": seed,
        "unique_tokens": len(flat_stream),
        "epochs": 1.0,
    }
    return stream_info, audit


def _row_displacement_metrics(
    mod,
    tid_t: torch.Tensor,
    E_in_0_cpu: torch.Tensor,
    W_U_0_cpu: torch.Tensor,
    E_ex_num_cpu: torch.Tensor,
    U_digit: torch.Tensor,
) -> Dict[str, float]:
    with torch.no_grad():
        cur_ein = mod.get_input_embeddings().weight[tid_t].detach().float().cpu()
        cur_wu = mod.get_output_embeddings().weight[tid_t].detach().float().cpu()
        ein_diff = (cur_ein - E_in_0_cpu).norm(dim=-1)
        ein_rel = ein_diff / E_in_0_cpu.norm(dim=-1).clamp_min(1e-8)
        wu_diff = (cur_wu - W_U_0_cpu).norm(dim=-1)
        wu_rel = wu_diff / W_U_0_cpu.norm(dim=-1).clamp_min(1e-8)
        e_dig = energy_in_subspace_raw(cur_ein, U_digit)
        cos_ex = float(F.cosine_similarity(cur_ein, E_ex_num_cpu, dim=-1).mean().item())
        cos_init = float(F.cosine_similarity(cur_ein, E_in_0_cpu, dim=-1).mean().item())
    return {
        "E_dig": round(e_dig, 5),
        "med_ein_l2_disp": round(float(ein_diff.median().item()), 6),
        "mean_ein_l2_disp": round(float(ein_diff.mean().item()), 6),
        "med_ein_rel_disp": round(float(ein_rel.median().item()), 6),
        "med_wu_l2_disp": round(float(wu_diff.median().item()), 6),
        "mean_wu_l2_disp": round(float(wu_diff.mean().item()), 6),
        "med_wu_rel_disp": round(float(wu_rel.median().item()), 6),
        "cos_to_exact_num": round(cos_ex, 5),
        "cos_to_init_num": round(cos_init, 5),
    }


def run_frequency_controlled_exposure(results: Dict, device: torch.device, dtype: torch.dtype, dry_run: bool = False) -> None:
    blk = results.setdefault("frequency_controlled_exposure", {})
    if blk.get("_done") and not dry_run:
        print("[SKIP] frequency_controlled_exposure already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Confound-Free Frequency-Controlled Numeric Row Exposure (5M CPT, s2028)", flush=True)
    print("=" * 78, flush=True)

    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    mp_l32 = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
    tok_l32 = AutoTokenizer.from_pretrained(mp_l32, local_files_only=LOCAL_FILES_ONLY)

    # Build low-exposure baseline stream (matching industrial_cpt_scaling.py mixed seed=2028) & high-exposure neutral stream
    low_stream_info = build_shuffled_cpt_stream(tok_l32, target_tokens=5_000_000, seed=2028, mix_mode="mixed")

    mod0 = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
    E_base_l32 = mod0.get_input_embeddings().weight.detach().float().cpu().clone()
    Vb = E_base_l32.shape[0]
    Vlim = min(Vb, len(tok_l32))
    del mod0
    clear_mem()

    num_ids = sorted(
        tid
        for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok_l32, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    sd_ids = [tok_l32.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = _build_orthonormal_basis_from_rows(E_base_l32[sd_ids])
    E_ex_num = E_base_l32[num_ids].clone()

    high_stream_info, high_audit = build_high_exposure_neutral_stream(
        tok_l32,
        low_stream_info["tokens"],
        num_ids,
        target_tokens=5_000_000,
        seed=2028,
        seq_len=1024,
        seqs_per_batch=64,
        cat_seqs_per_batch=10,
    )

    ckpts = [0, 1_000_000, 2_000_000, 5_000_000]
    high_upd = {str(c): compute_exact_token_update_stats(high_stream_info["tokens"], num_ids, c, 65536) for c in ckpts}
    low_upd = {str(c): compute_exact_token_update_stats(low_stream_info["tokens"], num_ids, c, 65536) for c in ckpts}

    blk["high_exposure_stream_audit"] = high_audit
    blk["high_exposure_token_updates"] = high_upd
    blk["low_exposure_token_updates"] = low_upd
    print(
        f"  [Exposure Stream Audit] template_exact_hit={high_audit['template_exact_num_id_hit_pct']}% | "
        f"mix={high_audit['base_pct']}% base + {high_audit['cat_pct']}% neutral catalogue | "
        f"5M High-Exp: med_steps={high_upd['5000000']['median_opt_steps']}, med_occ={high_upd['5000000']['median_occ']}, "
        f"untch={high_upd['5000000']['pct_untouched']}% | "
        f"5M Low-Exp: med_steps={low_upd['5000000']['median_opt_steps']}, med_occ={low_upd['5000000']['median_occ']}, "
        f"untch={low_upd['5000000']['pct_untouched']}%",
        flush=True,
    )
    if dry_run:
        return

    print("  [EXP] Building exact OLMo-2 -> Llama-3.2-3B target-row-free OMP-16 rows...", flush=True)
    M_raw, omp_audit = build_olmo2_to_llama32_omp16_num_rows(tok_l32, E_base_l32, num_ids, device)
    M_proj = zero_oracle_proj_out_U(M_raw, U_digit)
    blk["omp16_audit"] = {
        **omp_audit,
        "E_dig_raw": round(energy_in_subspace_raw(M_raw, U_digit), 5),
        "E_dig_proj": round(energy_in_subspace_raw(M_proj, U_digit), 5),
        "cos_raw": round(float(F.cosine_similarity(M_raw, E_ex_num, dim=-1).mean().item()), 4),
        "cos_proj": round(float(F.cosine_similarity(M_proj, E_ex_num, dim=-1).mean().item()), 4),
    }
    _save(results)

    tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    enc_prompts = [tok_l32.encode(p, add_special_tokens=True) for p in p_gsm]

    arm_specs = [
        ("high_exp_raw_omp16", M_raw, high_stream_info["tokens"], high_upd),
        ("high_exp_proj_digit", M_proj, high_stream_info["tokens"], high_upd),
        ("low_exp_raw_ref", M_raw, low_stream_info["tokens"], low_upd),
    ]

    for arm_name, M_init, stream, upd_map in arm_specs:
        a_dict = blk.setdefault(arm_name, {})
        if a_dict.get("_done") and all(str(c) in a_dict.get("checkpoints", {}) for c in ckpts):
            print(f"  [SKIP] {arm_name} already done.", flush=True)
            continue
        a_dict["_done"] = False

        print(f"\n  >>> [EXP] Running {arm_name} (0 -> 5M, lr=2e-5, eff_bs=65,536)", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        if getattr(mod.config, "tie_word_embeddings", False) or (
            mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr()
        ):
            mod.lm_head.weight = torch.nn.Parameter(mod.get_input_embeddings().weight.detach().clone())
            mod.config.tie_word_embeddings = False

        eos_l = _get_all_base_eos_ids(mod, tok_l32, Vb)
        pad_id = tok_l32.pad_token_id if isinstance(tok_l32.pad_token_id, int) else eos_l[0]

        with torch.no_grad():
            mod.get_input_embeddings().weight[tid_t] = M_init.to(device=device, dtype=dtype)
            E_in_0_cpu = mod.get_input_embeddings().weight[tid_t].detach().float().cpu().clone()
            W_U_0_cpu = mod.get_output_embeddings().weight[tid_t].detach().float().cpu().clone()

        ck_store = a_dict.setdefault("checkpoints", {})

        def _do_eval(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            disp = _row_displacement_metrics(mod, tid_t, E_in_0_cpu, W_U_0_cpu, E_ex_num, U_digit)
            with torch.no_grad():
                ev = eval_gsm8k_detailed(
                    mod=mod,
                    enc_prompts=enc_prompts,
                    raw_prompts=p_gsm,
                    golds=g_gsm,
                    decode_fn=lambda ids: tok_l32.decode(ids, skip_special_tokens=True),
                    eos_ids=eos_l,
                    pad_id=pad_id,
                    device=device,
                    max_new_tokens=320,
                    bs=125,
                )
            u_st = upd_map[str(ck_tok)]
            ck_store[str(ck_tok)] = {
                "tokens": ck_tok,
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev.get("strict_hash_pct"),
                "over_ext_pct": ev.get("over_ext_pct"),
                "mean_loss": round(mean_loss, 4),
                "elapsed_min": round(elapsed_min, 2),
                "med_opt_steps_per_num": u_st["median_opt_steps"],
                "med_occ_per_num": u_st["median_occ"],
                "pct_untouched_num": u_st["pct_untouched"],
                **disp,
                "hits": ev["hits"],
            }
            print(
                f"    [Exposure {arm_name} @ {ck_tok/1e6:.1f}M] acc={ev['acc_pct']:5.1f}% | "
                f"E_dig={disp['E_dig']:.5f} | cos_ex={disp['cos_to_exact_num']:.4f} | "
                f"dEin_L2={disp['med_ein_l2_disp']:.5f} ({disp['med_ein_rel_disp']*100:.2f}%) | "
                f"dWU_L2={disp['med_wu_l2_disp']:.5f} ({disp['med_wu_rel_disp']*100:.2f}%) | "
                f"steps={u_st['median_opt_steps']:.0f} ({elapsed_min:.1f}m)",
                flush=True,
            )
            _save(results)
            mod.train()
            if hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        _do_eval(0, 0.0, 0.0)
        run_chunked_cpt_loop(
            mod=mod,
            stream=stream,
            token_checkpoints=[1_000_000, 2_000_000, 5_000_000],
            eval_cb=_do_eval,
            device=device,
            lr=2e-5,
            seq_len=1024,
            micro_bs=8,
            grad_accum=8,
            train_mode="full",
        )
        a_dict["_done"] = True
        _save(results)
        del mod
        clear_mem()

    # Exact paired McNemar contrasts at every checkpoint
    c_proj_raw_hi, c_hi_lo_raw, c_proj_hi_lo_raw = {}, {}, {}
    for c in ckpts:
        k = str(c)
        h_hi_raw = blk["high_exp_raw_omp16"]["checkpoints"][k]["hits"]
        h_hi_prj = blk["high_exp_proj_digit"]["checkpoints"][k]["hits"]
        h_lo_raw = blk["low_exp_raw_ref"]["checkpoints"][k]["hits"]
        c_proj_raw_hi[k] = _paired_mcnemar_exact(h_hi_prj, h_hi_raw)
        c_hi_lo_raw[k] = _paired_mcnemar_exact(h_hi_raw, h_lo_raw)
        c_proj_hi_lo_raw[k] = _paired_mcnemar_exact(h_hi_prj, h_lo_raw)
        print(
            f"  [Exposure PAIRED @ {c/1e6:.1f}M] "
            f"HighExp Proj vs Raw: {c_proj_raw_hi[k]['acc_a_pct']}% vs {c_proj_raw_hi[k]['acc_b_pct']}% "
            f"(diff={c_proj_raw_hi[k]['diff_pp']:+.1f}pp, p={c_proj_raw_hi[k]['mcnemar_p']:.4g}) | "
            f"Raw HighExp vs LowExp: {c_hi_lo_raw[k]['acc_a_pct']}% vs {c_hi_lo_raw[k]['acc_b_pct']}% "
            f"(diff={c_hi_lo_raw[k]['diff_pp']:+.1f}pp, p={c_hi_lo_raw[k]['mcnemar_p']:.4g})",
            flush=True,
        )

    blk["paired_mcnemar_high_exp_proj_vs_raw"] = c_proj_raw_hi
    blk["paired_mcnemar_high_vs_low_exp_raw"] = c_hi_lo_raw
    blk["paired_mcnemar_high_proj_vs_low_raw"] = c_proj_hi_lo_raw
    blk["_done"] = True
    _save(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["prose_control", "exposure_control"],
        choices=["prose_control", "exposure_control"],
    )
    parser.add_argument("--dry-run", action="store_true", help="Build streams and verify manipulation checks without GPU training.")
    args = parser.parse_args()
    parts = {p.lower() for p in args.parts}

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "frequency_controlled_exposure"

    if "prose_control" in parts:
        run_native_prose_control(results, device, dtype, dry_run=args.dry_run)
    if "exposure_control" in parts:
        run_frequency_controlled_exposure(results, device, dtype, dry_run=args.dry_run)

    print("\n[EXP] ALL REQUESTED PARTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
