#!/usr/bin/env python3
"""
Clean Greedy-Subword Finnish Evaluation & Low-Resource Telugu and Thai Audits
==============================================================================
1. Evaluates Finnish Input/Both Split (companion to tydiqa_multilingual_audit.py) by splitting
   only the Finnish passage & question using greedy retained 1-4 char subwords (preserving
   English chat instructions), and audits non-zero vs zero calibration counts on Finnish.
2. Evaluates official TyDiQA-GoldP Telugu (Dravidian abugida, n=250) on Llama-3.1-8B & Qwen2.5-7B
   with real V_base \\ V_Mistral32k masks + Expected Mass retention (disjoint train cal).
3. Evaluates official MGSM-Thai (juletxara/mgsm 'th', n=250, unspaced Southeast Asian script)
   under real V_Llama3.1 \\ V_Mistral32k Thai-script exact-weight masking (Native / Input / Output / Both)
   + Expected Mass retention.
"""
from __future__ import annotations

import json
import os
import sys
import time
import unicodedata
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

from core.eval_harness import extract_pred_num
from core.model_registry import LOCAL_FILES_ONLY
from core.model_registry import resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import extract_gsm8k_gold, norm_num
from exact_weight_and_nonmath import split_surface_greedy_retained
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from tydiqa_multilingual_audit import (
    _paired_boot_mean_ci,
    build_prompt_ids as build_tydi_prompt_ids,
    build_unmasked_fallback_splitter,
    compute_retention_scores_tydiqa,
    evaluate_predictions as eval_tydi_preds,
    gold_masked_coverage,
    greedy_generate_masked,
    load_tydiqa_splits,
    split_seq_ids,
    strip_raw as strip_tydi_raw,
)

OUT_JSON = OUT_DIR / "finnish_telugu_thai_audit_results.json"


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


def _is_telugu_ch(c: str) -> bool:
    return 0x0C00 <= ord(c) <= 0x0C7F


def _is_thai_ch(c: str) -> bool:
    return 0x0E00 <= ord(c) <= 0x0E7F


def _is_latin_alpha(c: str) -> bool:
    return c.isalpha() and ("LATIN" in unicodedata.name(c, ""))


def build_greedy_content_only_prompt(
    tok,
    ctx: str,
    question: str,
    ban_ids: Set[int],
    ret_lookup: Dict[str, int],
    split_content: bool,
    max_ctx_chars: int = 1800,
) -> List[int]:
    """
    Build chat prompt splitting ONLY the passage and question with greedy 1-4 char retained
    subwords when `split_content=True`, NEVER shredding the English chat template/instructions!
    """
    ctx_s = ctx[:max_ctx_chars]
    prefix_str = "Passage:\n"
    mid_str = "\n\nQuestion: "
    suffix_str = (
        "\n\nExtract the exact short answer span directly from the passage in the same language as the question. "
        "Output ONLY the answer span with no explanation."
    )
    # Use chat template around a placeholder so system/header tokens stay 100% untouched
    marker = "<<<BODY_PLACEHOLDER>>>"
    full_tpl = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True)
    head_str, tail_str = full_tpl.split(marker, 1)

    head_ids = tok.encode(head_str + prefix_str, add_special_tokens=False)
    mid_ids = tok.encode(mid_str, add_special_tokens=False)
    tail_ids = tok.encode(suffix_str + tail_str, add_special_tokens=False)

    def _enc_field(txt: str) -> List[int]:
        raw = tok.encode(txt, add_special_tokens=False)
        if not split_content:
            return raw
        out = []
        for t in raw:
            if t not in ban_ids:
                out.append(t)
            else:
                s = decode_piece_surface_fixed(tok, t) or ""
                sp = split_surface_greedy_retained(s, ret_lookup, lambda ch: tok.encode(ch, add_special_tokens=False))
                sp = [x for x in sp if x not in ban_ids]
                if not sp:
                    for ch in s:
                        sp.extend(tok.encode(ch, add_special_tokens=False))
                out.extend(sp if sp else [t])
        return out

    return head_ids + _enc_field(ctx_s) + mid_ids + _enc_field(question) + tail_ids


def main() -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "finnish_telugu_thai_audit"

    tok_m = AutoTokenizer.from_pretrained(resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3"), local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs = {decode_piece_surface_fixed(tok_m, tid) for tid in range(len(tok_m))}
    mistral_surfs.discard(None)

    eval_tydi, cal_tydi = load_tydiqa_splits(["finnish", "telugu"], n_eval=250, n_cal=150)

    # -------------------------------------------------------------------------
    # 1. Clean Finnish (Llama-3.1-8B + Qwen2.5-7B) + Telugu (Llama-3.1-8B + Qwen2.5-7B)
    # -------------------------------------------------------------------------
    for mtag, mname, run_ret in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct", True),
        ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", False),
    ]:
        m_res = results.setdefault(mtag, {})
        if m_res.get("_done"):
            print(f"[SKIP] {mtag} already done.", flush=True)
            continue
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        sp_ids = set(tok.all_special_ids)
        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}

        # (a) Clean Finnish (greedy retained 1-4 char subwords on passage+question ONLY!)
        if not m_res.get("finnish_clean", {}).get("_done"):
            ban_fi = {
                tid for tid, s in surf_map.items()
                if tid not in sp_ids and s and "\ufffd" not in s
                and sum(1 for c in s if _is_latin_alpha(c)) >= 4
                and s not in mistral_surfs
            }
            ret_lkp = {
                s: tid for tid, s in surf_map.items()
                if tid not in sp_ids and tid not in ban_fi and s and "\ufffd" not in s and len(s) <= 4
            }
            items = eval_tydi["finnish"]
            nat_p = [build_greedy_content_only_prompt(tok, it["context"], it["question"], ban_fi, ret_lkp, False) for it in items]
            spl_p = [build_greedy_content_only_prompt(tok, it["context"], it["question"], ban_fi, ret_lkp, True) for it in items]

            p_nat = greedy_generate_masked(mod, tok, nat_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            p_inp = greedy_generate_masked(mod, tok, spl_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            p_out = greedy_generate_masked(mod, tok, nat_p, ban_fi, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            p_bth = greedy_generate_masked(mod, tok, spl_p, ban_fi, eos_set, pad_id, device, max_new_tokens=48, bs=50)
            ev_nat, ev_inp, ev_out, ev_bth = eval_tydi_preds(p_nat, items), eval_tydi_preds(p_inp, items), eval_tydi_preds(p_out, items), eval_tydi_preds(p_bth, items)
            print(
                f"  [{mtag} | finnish_clean] EM: Nat={ev_nat['em_pct']}% Inp={ev_inp['em_pct']}% Out={ev_out['em_pct']}% Both={ev_bth['em_pct']}% | "
                f"CF1: Nat={ev_nat['char_f1_pct']}% Inp={ev_inp['char_f1_pct']}% Out={ev_out['char_f1_pct']}% Both={ev_bth['char_f1_pct']}%",
                flush=True,
            )
            fi_block = {
                "n_masked": len(ban_fi),
                "native": strip_tydi_raw(ev_nat),
                "input_split": strip_tydi_raw(ev_inp),
                "output_split": strip_tydi_raw(ev_out),
                "both_split": strip_tydi_raw(ev_bth),
                "mcnemar_em_out_vs_nat": _paired_mcnemar_exact(ev_out["em_hits"], ev_nat["em_hits"]),
                "mcnemar_em_out_vs_inp": _paired_mcnemar_exact(ev_out["em_hits"], ev_inp["em_hits"]),
                "boot_charf1_out_vs_inp": _paired_boot_mean_ci(ev_out["char_f1_vals"], ev_inp["char_f1_vals"]),
                "_done": True,
            }
            # Audit non-zero calibration token counts for Finnish Expected Mass vs Freq/Top-1
            if run_ret:
                cal_fi = cal_tydi["finnish"]
                seen_cal = set()
                for it in cal_fi:
                    txt = f"{it['context']}\n{it['question']}\n{' '.join(it['answers'][:1])}"
                    for t in tok.encode(txt, add_special_tokens=False)[:512]:
                        if t in ban_fi:
                            seen_cal.add(t)
                fi_block["n_masked_seen_in_150_cal_docs"] = len(seen_cal)
                print(f"    [Finnish Cal Audit] {len(seen_cal)} / {len(ban_fi)} masked tokens ever appeared in 150 cal docs!", flush=True)
            m_res["finnish_clean"] = fi_block
            _save(results)

        # (b) TyDiQA-Telugu (Dravidian abugida, n=250)
        if not m_res.get("telugu", {}).get("_done"):
            ban_te = {
                tid for tid, s in surf_map.items()
                if tid not in sp_ids and s and "\ufffd" not in s
                and sum(1 for c in s if _is_telugu_ch(c)) >= 2
                and s not in mistral_surfs
            }
            items = eval_tydi["telugu"]
            splitter = build_unmasked_fallback_splitter(tok, ban_te)
            nat_p = [build_tydi_prompt_ids(tok, it) for it in items]
            spl_p = [split_seq_ids(p, splitter) for p in nat_p]

            p_nat = greedy_generate_masked(mod, tok, nat_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=16)
            p_inp = greedy_generate_masked(mod, tok, spl_p, None, eos_set, pad_id, device, max_new_tokens=48, bs=16)
            p_out = greedy_generate_masked(mod, tok, nat_p, ban_te, eos_set, pad_id, device, max_new_tokens=48, bs=16)
            p_bth = greedy_generate_masked(mod, tok, spl_p, ban_te, eos_set, pad_id, device, max_new_tokens=48, bs=16)
            ev_nat, ev_inp, ev_out, ev_bth = eval_tydi_preds(p_nat, items), eval_tydi_preds(p_inp, items), eval_tydi_preds(p_out, items), eval_tydi_preds(p_bth, items)
            print(
                f"  [{mtag} | telugu] mask={len(ban_te)} | EM: Nat={ev_nat['em_pct']}% Inp={ev_inp['em_pct']}% Out={ev_out['em_pct']}% Both={ev_bth['em_pct']}% | "
                f"CF1: Nat={ev_nat['char_f1_pct']}% Inp={ev_inp['char_f1_pct']}% Out={ev_out['char_f1_pct']}% Both={ev_bth['char_f1_pct']}%",
                flush=True,
            )
            te_blk = {
                "n_masked": len(ban_te),
                "native": strip_tydi_raw(ev_nat),
                "input_split": strip_tydi_raw(ev_inp),
                "output_split": strip_tydi_raw(ev_out),
                "both_split": strip_tydi_raw(ev_bth),
                "mcnemar_em_out_vs_nat": _paired_mcnemar_exact(ev_out["em_hits"], ev_nat["em_hits"]),
                "mcnemar_em_out_vs_inp": _paired_mcnemar_exact(ev_out["em_hits"], ev_inp["em_hits"]),
                "boot_charf1_out_vs_nat": _paired_boot_mean_ci(ev_out["char_f1_vals"], ev_nat["char_f1_vals"]),
                "_done": True,
            }
            if run_ret and len(ban_te) > 100:
                ret_sc = compute_retention_scores_tydiqa(mod, tok, cal_tydi["telugu"], ban_te, device)
                te_ret = {"n_masked_pool": ret_sc["n_masked_pool"], "budgets": {}}
                for B in [300, 500]:
                    if B >= len(ban_te):
                        continue
                    b_out = {}
                    arm_ev = {}
                    for mk, rk in [("corpus_freq", "corpus_freq_ranked"), ("top1_argmax", "top1_argmax_ranked"), ("expected_mass", "expected_mass_ranked")]:
                        ks = set(ret_sc[rk][:B])
                        pr = greedy_generate_masked(mod, tok, nat_p, ban_te - ks, eos_set, pad_id, device, max_new_tokens=48, bs=16)
                        ev = eval_tydi_preds(pr, items)
                        arm_ev[mk] = ev
                        b_out[mk] = {**strip_tydi_raw(ev), "gold_masked_cov_pct": gold_masked_coverage(tok, items, ban_te, ks)}
                    b_out["boot_charf1_exp_vs_strict"] = _paired_boot_mean_ci(arm_ev["expected_mass"]["char_f1_vals"], ev_out["char_f1_vals"])
                    b_out["boot_charf1_exp_vs_top1"] = _paired_boot_mean_ci(arm_ev["expected_mass"]["char_f1_vals"], arm_ev["top1_argmax"]["char_f1_vals"])
                    te_ret["budgets"][str(B)] = b_out
                    print(f"    [Telugu Ret B={B}] Strict={ev_out['char_f1_pct']} Freq={b_out['corpus_freq']['char_f1_pct']} Top1={b_out['top1_argmax']['char_f1_pct']} ExpMass={b_out['expected_mass']['char_f1_pct']}", flush=True)
                te_blk["expected_mass_retention"] = te_ret
            m_res["telugu"] = te_blk
            _save(results)

        # (c) Official MGSM-Thai (n=250, Llama-3.1-8B only, masking ONLY multi-char Thai tokens missing in Mistral-32k!)
        if run_ret and not m_res.get("mgsm_thai_250", {}).get("_done"):
            print("  [llama31_8b | mgsm_thai_250] Loading official juletxara/mgsm 'th'...", flush=True)
            ds_th = load_dataset("juletxara/mgsm", "th", split="test")
            th_items = list(ds_th)[:250]
            ban_th = {
                tid for tid, s in surf_map.items()
                if tid not in sp_ids and s and "\ufffd" not in s
                and sum(1 for c in s if _is_thai_ch(c)) >= 2
                and s not in mistral_surfs
            }
            th_splitter = build_unmasked_fallback_splitter(tok, ban_th)

            def _th_prompt(q: str) -> List[int]:
                msg = f"คำถาม: {q}\nกรุณาแสดงวิธีทำทีละขั้นตอน และเขียนคำตอบสุดท้ายในบรรทัดสุดท้ายในรูปแบบ '#### <ตัวเลข>'"
                txt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
                return tok.encode(txt, add_special_tokens=False)

            nat_p = [_th_prompt(it["question"]) for it in th_items]
            spl_p = [split_seq_ids(p, th_splitter) for p in nat_p]
            golds = [norm_num(str(it["answer_number"])) for it in th_items]

            def _eval_th(pl: List[List[int]], ban: Optional[Set[int]]) -> Dict:
                outs = greedy_generate_masked(mod, tok, pl, ban, eos_set, pad_id, device, max_new_tokens=320, bs=25)
                hits = []
                for txt, g in zip(outs, golds):
                    pr = extract_pred_num(txt)
                    hits.append(1 if (pr and norm_num(pr) == g) else 0)
                return {"n": len(hits), "acc_pct": round(float(np.mean(hits) * 100.0), 2), "hits": hits}

            ev_nat = _eval_th(nat_p, None)
            ev_inp = _eval_th(spl_p, None)
            ev_out = _eval_th(nat_p, ban_th)
            ev_bth = _eval_th(spl_p, ban_th)
            print(
                f"  [llama31_8b | mgsm_thai_250] Thai mask={len(ban_th)} (digits UNMASKED!) | "
                f"Nat={ev_nat['acc_pct']}% Inp={ev_inp['acc_pct']}% Out={ev_out['acc_pct']}% Both={ev_bth['acc_pct']}%",
                flush=True,
            )
            m_res["mgsm_thai_250"] = {
                "n_masked_thai_only": len(ban_th),
                "native_pct": ev_nat["acc_pct"],
                "input_split_pct": ev_inp["acc_pct"],
                "output_split_pct": ev_out["acc_pct"],
                "both_split_pct": ev_bth["acc_pct"],
                "mcnemar_out_vs_nat": _paired_mcnemar_exact(ev_out["hits"], ev_nat["hits"]),
                "mcnemar_out_vs_inp": _paired_mcnemar_exact(ev_out["hits"], ev_inp["hits"]),
                "_done": True,
            }
            _save(results)

        m_res["_done"] = True
        _save(results)
        del mod
        clear_mem()

    print("\n[EXP] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
