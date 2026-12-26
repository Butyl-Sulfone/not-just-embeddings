#!/usr/bin/env python3
"""
Cross-Series, MBPP-257, & Serving Overhead Suite: Additional Model Families (Mistral-Nemo-12B & Qwen3-8B),
         MBPP Executable Pass@1, and Real Serving Latency / VRAM Overhead Audit for Expected Mass Retention
=================================================================================
  Part A (`families`, ~25 min): Additional Model Families
    - Mistral-Nemo-Instruct-2407 (131k Tekken BPE) & Qwen3-8B (151k BPE)
    - Exact-Weight 2x2 (Native / Input Split / Output Split / Both Split) on:
        (i)  HotpotQA (n=150, real Mistral-32k mask)
        (ii) TyDiQA-Arabic (n=250, real Mistral-32k mask)

  Part B (`mbpp`, ~20 min): Second Executable Code Benchmark — Official MBPP Sanitized Test (n=257)
    - Qwen2.5-Coder-7B-Instruct -> DeepSeek-CoderTok (real V_QwenCoder \\ V_DSCoder mask):
      Native vs Input Split vs Output Split vs Expected Mass Retention (Corpus Freq, Top-1, Expected Mass
      at B=3,000 calibrated strictly on disjoint MBPP train).

  Part C (`latency`, ~3 min): Wall-Clock Serving Latency & Peak VRAM Audit for Expected Mass (+1.1k / +3k rows)
    - Measures prefill TTFT, decode tok/s, and lm_head/embed VRAM overhead on Llama-3.1-8B & Qwen2.5-Coder-7B.
"""
from __future__ import annotations

import argparse
import gc
import json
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

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from core.eval_harness import LOCAL_BENCH_DIR, extract_python_code, load_hotpotqa_items, run_python_unit_test
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from exact_weight_and_nonmath import (
    build_hotpot_gold_context,
    split_surface_greedy_retained,
)
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from tydiqa_multilingual_audit import (
    _paired_boot_mean_ci,
    build_prompt_ids as build_tydi_prompt_ids,
    build_real_donor_mask,
    build_unmasked_fallback_splitter,
    evaluate_predictions as eval_tydi_preds,
    greedy_generate_masked,
    load_tydiqa_splits,
    split_seq_ids,
    strip_raw as strip_tydi_raw,
)
from opendomain_micro_cpt_and_mediation import eval_hotpot500_chat

OUT_JSON = OUT_DIR / "extra_families_mbpp_and_latency_results.json"
HOTPOT_150 = LOCAL_BENCH_DIR / "hotpotqa_150.json"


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


def run_extra_families(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    blk = results.setdefault("extra_model_families", {})
    if blk.get("_done"):
        print("[SKIP] extra_model_families already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Additional Model Families: Mistral-Nemo-12B (Tekken 131k) & Qwen3-8B (BPE 151k)", flush=True)
    print("=" * 78, flush=True)

    hp_items = load_hotpotqa_items(150)
    hp_golds = [it["answer"].strip() for it in hp_items]
    eval_tydi, _ = load_tydiqa_splits(["arabic"], n_eval=250, n_cal=10)
    ar_items = eval_tydi["arabic"]

    tok_m = AutoTokenizer.from_pretrained(resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3"), local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs = {decode_piece_surface_fixed(tok_m, tid) for tid in range(len(tok_m))}
    mistral_surfs.discard(None)

    for mtag, mname, disable_think in [
        ("mistral_nemo_12b", "mistralai/Mistral-Nemo-Instruct-2407", False),
        ("qwen3_8b", "Qwen/Qwen3-8B", True),
    ]:
        m_res = blk.setdefault(mtag, {})
        if m_res.get("_done"):
            print(f"  [SKIP] {mtag} already done.", flush=True)
            continue
        mp = resolve_model_id(mname)
        print(f"\n  >>> [EXP] Loading {mtag} from {mp}", flush=True)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

        def _fmt_chat(user_msg: str) -> List[int]:
            msgs = [{"role": "user", "content": user_msg}]
            if disable_think:
                try:
                    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return tok.encode(txt, add_special_tokens=False)

        # 1. HotpotQA n=150 (real Mistral-32k mask)
        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
        sp_ids = set(tok.all_special_ids)
        ban_en = {
            tid for tid, s in surf_map.items()
            if tid not in sp_ids and s and "\ufffd" not in s and s.isascii()
            and len((s[1:] if s.startswith(" ") else s)) >= 2
            and (s[1:] if s.startswith(" ") else s).isalpha()
            and s not in mistral_surfs
        }
        hp_splitter = build_unmasked_fallback_splitter(tok, ban_en)
        hp_nat_p = [
            _fmt_chat(
                "Read the passages and answer the question with ONLY the exact short answer "
                "(a name, phrase, year, yes, or no). Do not include any explanation or extra words.\n\n"
                f"Passages:\n{build_hotpot_gold_context(it)}\n\nQuestion: {it['question'].strip()}"
            )
            for it in hp_items
        ]
        hp_spl_p = [split_seq_ids(p, hp_splitter) for p in hp_nat_p]

        ev_hp_nat = eval_hotpot500_chat(mod, tok, hp_nat_p, hp_golds, None, eos_set, pad_id, device, bs=25)
        ev_hp_inp = eval_hotpot500_chat(mod, tok, hp_spl_p, hp_golds, None, eos_set, pad_id, device, bs=25)
        ev_hp_out = eval_hotpot500_chat(mod, tok, hp_nat_p, hp_golds, ban_en, eos_set, pad_id, device, bs=25)
        ev_hp_bth = eval_hotpot500_chat(mod, tok, hp_spl_p, hp_golds, ban_en, eos_set, pad_id, device, bs=25)
        print(
            f"    [{mtag} | HotpotQA-150] mask={len(ban_en)} | EM: Nat={ev_hp_nat['em_pct']}% Inp={ev_hp_inp['em_pct']}% Out={ev_hp_out['em_pct']}% Both={ev_hp_bth['em_pct']}%",
            flush=True,
        )

        # 2. TyDiQA-Arabic n=250 (real Mistral-32k mask)
        ban_ar, _, ar_mstats = build_real_donor_mask(tok, tok_m, Vb, "arabic")
        ar_splitter = build_unmasked_fallback_splitter(tok, ban_ar)
        ar_nat_p = [
            _fmt_chat(
                f"Passage:\n{it['context'][:1800]}\n\nQuestion: {it['question']}\n\n"
                "Extract the exact short answer span directly from the passage in the same language as the question. "
                "Output ONLY the answer span with no explanation."
            )
            for it in ar_items
        ]
        ar_spl_p = [split_seq_ids(p, ar_splitter) for p in ar_nat_p]
        p_ar_nat = greedy_generate_masked(mod, tok, ar_nat_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=25)
        p_ar_inp = greedy_generate_masked(mod, tok, ar_spl_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=25)
        p_ar_out = greedy_generate_masked(mod, tok, ar_nat_p, ban_ar, eos_set, pad_id, device, max_new_tokens=48, bs=25)
        p_ar_bth = greedy_generate_masked(mod, tok, ar_spl_p, ban_ar, eos_set, pad_id, device, max_new_tokens=48, bs=25)
        ev_ar_nat = eval_tydi_preds(p_ar_nat, ar_items)
        ev_ar_inp = eval_tydi_preds(p_ar_inp, ar_items)
        ev_ar_out = eval_tydi_preds(p_ar_out, ar_items)
        ev_ar_bth = eval_tydi_preds(p_ar_bth, ar_items)
        print(
            f"    [{mtag} | TyDiQA-Arabic] mask={len(ban_ar)} | Char-F1: Nat={ev_ar_nat['char_f1_pct']}% Inp={ev_ar_inp['char_f1_pct']}% Out={ev_ar_out['char_f1_pct']}% Both={ev_ar_bth['char_f1_pct']}%",
            flush=True,
        )

        m_res["vocab_size"] = Vb
        m_res["hotpotqa_150"] = {
            "n_masked": len(ban_en),
            "native": {k: v for k, v in ev_hp_nat.items() if k not in ("hits", "f1_vals")},
            "input_split": {k: v for k, v in ev_hp_inp.items() if k not in ("hits", "f1_vals")},
            "output_split": {k: v for k, v in ev_hp_out.items() if k not in ("hits", "f1_vals")},
            "both_split": {k: v for k, v in ev_hp_bth.items() if k not in ("hits", "f1_vals")},
            "mcnemar_em_out_vs_nat": _paired_mcnemar_exact(ev_hp_out["hits"], ev_hp_nat["hits"]),
            "mcnemar_em_out_vs_inp": _paired_mcnemar_exact(ev_hp_out["hits"], ev_hp_inp["hits"]),
        }
        m_res["tydiqa_arabic_250"] = {
            "mask_stats": ar_mstats,
            "native": strip_tydi_raw(ev_ar_nat),
            "input_split": strip_tydi_raw(ev_ar_inp),
            "output_split": strip_tydi_raw(ev_ar_out),
            "both_split": strip_tydi_raw(ev_ar_bth),
            "mcnemar_em_out_vs_nat": _paired_mcnemar_exact(ev_ar_out["em_hits"], ev_ar_nat["em_hits"]),
            "boot_charf1_out_vs_nat": _paired_boot_mean_ci(ev_ar_out["char_f1_vals"], ev_ar_nat["char_f1_vals"]),
        }
        m_res["_done"] = True
        _save(results)
        del mod
        clear_mem()

    blk["_done"] = True
    _save(results)


def run_mbpp_pass1(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    blk = results.setdefault("mbpp_sanitized_257", {})
    if blk.get("_done"):
        print("[SKIP] mbpp_sanitized_257 already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Official MBPP Sanitized Test (n=257) Executable Pass@1 + Expected Mass Retention", flush=True)
    print("=" * 78, flush=True)

    ds_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    ds_train = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    test_items = list(ds_test)
    train_items = list(ds_train)
    # Hard verify 0 task_id overlap
    test_ids = {x["task_id"] for x in test_items}
    train_ids = {x["task_id"] for x in train_items}
    assert len(test_ids & train_ids) == 0

    mp = resolve_model_id("Qwen/Qwen2.5-Coder-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    tok_ds = AutoTokenizer.from_pretrained(resolve_model_id("deepseek-ai/deepseek-coder-1.3b-instruct"), local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

    # Real V_QwenCoder \ V_DeepSeekCoder mask (preserving all single-char & byte tokens)
    ds_surfs = {decode_piece_surface_fixed(tok_ds, tid) for tid in range(len(tok_ds))}
    ds_surfs.discard(None)
    sp_ids = set(tok.all_special_ids)
    masked_ids = set()
    for tid in range(Vlim):
        if tid in sp_ids:
            continue
        s = decode_piece_surface_fixed(tok, tid)
        if s and len(s) >= 2 and s not in ds_surfs:
            masked_ids.add(tid)
    splitter = build_unmasked_fallback_splitter(tok, masked_ids)

    def _mbpp_prompt(it: Dict) -> List[int]:
        tests_str = "\n".join(it["test_list"][:1])
        msg = (
            f"Write a Python function to solve the following task. Output ONLY valid Python code inside ```python ... ```.\n\n"
            f"Task: {it['prompt']}\n"
            f"Example test:\n{tests_str}"
        )
        txt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        return tok.encode(txt, add_special_tokens=False)

    nat_prompts = [_mbpp_prompt(it) for it in test_items]
    spl_prompts = [split_seq_ids(p, splitter) for p in nat_prompts]

    def _eval_mbpp(p_lists: List[List[int]], ban: Optional[Set[int]]) -> Dict:
        outs = greedy_generate_masked(mod, tok, p_lists, ban, eos_set, pad_id, device, max_new_tokens=256, bs=43)
        hits = []
        for out_txt, it in zip(outs, test_items):
            code = extract_python_code(out_txt, "")
            tcode = "\n".join(it.get("test_imports", [])) + "\n" + "\n".join(it["test_list"]) + "\n"
            st = run_python_unit_test(code, tcode, timeout_sec=3.0)
            hits.append(1 if str(st).upper() == "PASS" else 0)
        return {"n": len(hits), "pass1_pct": round(float(np.mean(hits) * 100.0), 2), "hits": hits}

    ev_nat = _eval_mbpp(nat_prompts, None)
    ev_inp = _eval_mbpp(spl_prompts, None)
    ev_out = _eval_mbpp(nat_prompts, masked_ids)
    print(f"  [EXP] MBPP-257 (mask={len(masked_ids)}): Native={ev_nat['pass1_pct']}% | InputSplit={ev_inp['pass1_pct']}% | OutputSplit={ev_out['pass1_pct']}%", flush=True)

    # Expected Mass retention calibrated strictly on disjoint MBPP train (120 docs).
    m_list = sorted(i for i in masked_ids if i < Vb)
    m_t = torch.tensor(m_list, dtype=torch.long, device=device)
    m_set = set(m_list)
    freq_cnt = Counter()
    top1_cnt = torch.zeros(Vb, dtype=torch.float64, device=device)
    exp_mass = torch.zeros(len(m_list), dtype=torch.float64, device=device)
    with torch.no_grad():
        for it in train_items:
            txt = f"# {it['prompt']}\n{it['code']}\n"
            ids = tok.encode(txt, add_special_tokens=False)[:512]
            if len(ids) < 4:
                continue
            for t in ids:
                if t in m_set:
                    freq_cnt[t] += 1
            inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            lg = mod(input_ids=inp, use_cache=False).logits[0].float()
            pr = F.softmax(lg, dim=-1)
            exp_mass += pr[:, m_t].sum(dim=0).double()
            t1 = lg.argmax(dim=-1)
            top1_cnt.scatter_add_(0, t1, torch.ones_like(t1, dtype=torch.float64))

    em_arr = exp_mass.cpu().numpy()
    t1_arr = top1_cnt[m_t].cpu().numpy()
    fr_arr = np.array([freq_cnt.get(tid, 0) for tid in m_list], dtype=np.float64)
    ord_em = [m_list[i] for i in np.argsort(-em_arr)]
    ord_t1 = [m_list[i] for i in np.argsort(-t1_arr)]
    ord_fr = [m_list[i] for i in np.argsort(-fr_arr)]

    ret_res = {}
    for B in [1500, 3000]:
        ev_fr = _eval_mbpp(nat_prompts, masked_ids - set(ord_fr[:B]))
        ev_t1 = _eval_mbpp(nat_prompts, masked_ids - set(ord_t1[:B]))
        ev_em = _eval_mbpp(nat_prompts, masked_ids - set(ord_em[:B]))
        ret_res[str(B)] = {
            "corpus_freq_pct": ev_fr["pass1_pct"],
            "top1_argmax_pct": ev_t1["pass1_pct"],
            "expected_mass_pct": ev_em["pass1_pct"],
            "mcnemar_em_vs_strict": _paired_mcnemar_exact(ev_em["hits"], ev_out["hits"]),
            "mcnemar_em_vs_top1": _paired_mcnemar_exact(ev_em["hits"], ev_t1["hits"]),
            "mcnemar_em_vs_freq": _paired_mcnemar_exact(ev_em["hits"], ev_fr["hits"]),
        }
        print(f"  [EXP] MBPP Retention B={B}: Strict={ev_out['pass1_pct']}% | Freq={ev_fr['pass1_pct']}% | Top1={ev_t1['pass1_pct']}% | ExpMass={ev_em['pass1_pct']}%", flush=True)

    blk.update({
        "n_test": len(test_items),
        "n_train_cal": len(train_items),
        "n_masked": len(masked_ids),
        "native_pass1_pct": ev_nat["pass1_pct"],
        "input_split_pass1_pct": ev_inp["pass1_pct"],
        "output_split_pass1_pct": ev_out["pass1_pct"],
        "mcnemar_out_vs_nat": _paired_mcnemar_exact(ev_out["hits"], ev_nat["hits"]),
        "mcnemar_out_vs_inp": _paired_mcnemar_exact(ev_out["hits"], ev_inp["hits"]),
        "retention": ret_res,
        "_done": True,
    })
    _save(results)
    del mod
    clear_mem()


@torch.no_grad()
def run_serving_latency(results: Dict, device: torch.device, dtype: torch.dtype) -> None:
    blk = results.setdefault("serving_latency_audit", {})
    if blk.get("_done"):
        print("[SKIP] serving_latency_audit already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("Serving Latency & VRAM Overhead of Expected Mass Retention (+1.1k / +3k rows)", flush=True)
    print("=" * 78, flush=True)

    for mtag, mname in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct"),
        ("qwen25_coder_7b", "Qwen/Qwen2.5-Coder-7B-Instruct"),
    ]:
        mp = resolve_model_id(mname)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        E0 = mod.get_input_embeddings().weight.detach().clone()
        W0 = mod.get_output_embeddings().weight.detach().clone()
        V0, d = E0.shape
        m_bench = {}

        for extra_k in [0, 1100, 3000]:
            V_new = V0 + extra_k
            new_emb = torch.nn.Embedding(V_new, d, device=device, dtype=dtype)
            new_lm = torch.nn.Linear(d, V_new, bias=False, device=device, dtype=dtype)
            new_emb.weight.data[:V0].copy_(E0)
            new_lm.weight.data[:V0].copy_(W0)
            if extra_k > 0:
                new_emb.weight.data[V0:].copy_(E0[:extra_k])
                new_lm.weight.data[V0:].copy_(W0[:extra_k])
            mod.set_input_embeddings(new_emb)
            mod.set_output_embeddings(new_lm)

            # Time prefill (bs=16, seq=512) + 128 decode steps across 3 repeats after 1 warmup
            inp = torch.randint(10, 1000, (16, 512), dtype=torch.long, device=device)
            # Warmup
            out = mod(input_ids=inp, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            for _ in range(8):
                out = mod(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
            del past, out
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            prefill_ms_list, decode_tps_list = [], []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = mod(input_ids=inp, use_cache=True)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                prefill_ms_list.append((t1 - t0) * 1000.0)

                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                td0 = time.perf_counter()
                n_dec = 128
                for _ in range(n_dec):
                    out = mod(input_ids=nxt, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                td1 = time.perf_counter()
                decode_tps_list.append((16 * n_dec) / (td1 - td0))
                del past, out

            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            extra_param_mb = (2 * extra_k * d * 2) / (1024 ** 2)  # bf16 input+output rows
            m_bench[f"plus_{extra_k}"] = {
                "vocab_size": V_new,
                "vocab_overhead_pct": round(100.0 * extra_k / V0, 2),
                "prefill_ms_bs16_512": round(float(np.mean(prefill_ms_list)), 2),
                "decode_tok_per_sec_bs16": round(float(np.mean(decode_tps_list)), 1),
                "extra_embed_vram_mb": round(extra_param_mb, 2),
                "peak_vram_mb": round(peak_mb, 1),
            }
            print(
                f"  [Audit {mtag} +{extra_k}] prefill={m_bench[f'plus_{extra_k}']['prefill_ms_bs16_512']:.1f}ms | "
                f"decode={m_bench[f'plus_{extra_k}']['decode_tok_per_sec_bs16']:.1f} tok/s | "
                f"extra_vram={extra_param_mb:.1f} MB",
                flush=True,
            )
            del new_emb, new_lm
            clear_mem()

        # Relative overhead vs +0
        base_tps = m_bench["plus_0"]["decode_tok_per_sec_bs16"]
        for k in ["plus_1100", "plus_3000"]:
            m_bench[k]["decode_tps_delta_pct"] = round(100.0 * (m_bench[k]["decode_tok_per_sec_bs16"] - base_tps) / base_tps, 2)
        blk[mtag] = m_bench
        del mod, E0, W0
        clear_mem()
        _save(results)

    blk["_done"] = True
    _save(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["families", "mbpp", "latency"],
        choices=["families", "mbpp", "latency"],
    )
    args = parser.parse_args()
    parts = {p.lower() for p in args.parts}

    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "extra_families_mbpp_and_latency"

    if "latency" in parts:
        run_serving_latency(results, device, dtype)
    if "mbpp" in parts:
        run_mbpp_pass1(results, device, dtype)
    if "families" in parts:
        run_extra_families(results, device, dtype)

    print("\n[EXP] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
