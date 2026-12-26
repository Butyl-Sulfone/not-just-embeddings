#!/usr/bin/env python3
"""
Full-Test-Set Verification (No-Slice-Bias Audit & Scaled HotpotQA n=500)
====================================================================================
  Part 1 (GSM8K FULL n=1,319 on Llama-3.1-8B-Instruct, bs=125):
    - Exact-Weight Native vs. Output-Only Split (banning multi-digit atoms)
    - Zero-Oracle OLMo-2 (cl100k) OMP-16: Raw vs. ProjDigit (B=1.1k multi-digit feedback)
    - Reports full n=1,319 accuracy, [0:250] vs. [250:1319] two-sided Fisher slice-bias
      test, and full n=1,319 exact two-sided McNemar + 10,000-draw paired bootstrap 95% CI.

  Part 2 (Scaled Open-Domain HotpotQA n=500 on Llama-3.1-8B-Instruct, bs=50):
    - Official distractor validation[:500] under real Mistral-32k output mask
    - Strictly ZERO-overlap 320-doc calibration (80 GSM8K-train + 80 Python + 80 ARC-cal +
      80 decontaminated FineWeb-Edu prose, hard-asserted 0 overlap with all 500 HotpotQA items)
    - Compares Native, Strict Output Split (B=0), Corpus Freq (3k), Top-1 Argmax (3k), and
      Full-Softmax Expected Mass (3k) on All-500 and Multi-Char Entity subset, plus exact
      gold-entity coverage and [0:150] vs. [150:500] slice-bias check.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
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

from core.eval_harness import LOCAL_BENCH_DIR
from core.experiment_utils import OUT_DIR
from core.model_registry import LOCAL_FILES_ONLY

OUT_JSON = OUT_DIR / "fulltest_verification_results.json"
DEFAULT_CORPUS = os.environ.get("CPT_CORPUS_PATH", str(ROOT.parent / "data" / "cpt_corpus_mixed.jsonl"))


def clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save(data: Dict, path: Path = OUT_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _paired_mcnemar_exact(hits_a: Sequence[int], hits_b: Sequence[int], n_boot: int = 10000, seed: int = 2027) -> Dict:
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


def _slice_bias_check(hits: Sequence[int], prefix_k: int) -> Dict:
    from scipy.stats import fisher_exact

    h = np.asarray(hits, dtype=np.int64)
    a = h[:prefix_k]
    b = h[prefix_k:]
    if len(b) == 0:
        return {"n_full": len(h), "full_pct": round(float(h.mean() * 100.0), 2)}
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


def _stage_hotpot_500() -> Tuple[List[Dict], Dict]:
    hp500_path = LOCAL_BENCH_DIR / "hotpotqa_500.json"
    hp150_path = LOCAL_BENCH_DIR / "hotpotqa_150.json"
    if not hp500_path.exists():
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:500]")
        items = list(ds)
        hp500_path.parent.mkdir(parents=True, exist_ok=True)
        hp500_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    else:
        items = json.loads(hp500_path.read_text(encoding="utf-8"))

    meta = {"n_loaded": len(items), "path": str(hp500_path)}
    if hp150_path.exists():
        old150 = json.loads(hp150_path.read_text(encoding="utf-8"))[:150]
        exact_prefix_match = all(
            items[i].get("question") == old150[i].get("question") and items[i].get("answer") == old150[i].get("answer")
            for i in range(min(150, len(items), len(old150)))
        )
        meta["matches_hotpotqa_150_prefix"] = exact_prefix_match
    return items, meta


@torch.no_grad()
def _generate_masked_gsm8k(
    mod,
    enc_list: List[List[int]],
    golds: List[str],
    decode_fn,
    eos_ids: Sequence[int],
    pad_id: int,
    device: torch.device,
    ban_t: Optional[torch.Tensor] = None,
    max_new_tokens: int = 320,
    bs: int = 125,
) -> Dict:
    from core.eval_harness import extract_pred_num, norm_num

    eos_set = set(eos_ids)
    all_g: List[List[int]] = []
    for s0 in range(0, len(enc_list), bs):
        ch = enc_list[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = op.past_key_values
        lg = op.logits[:, -1, :].float()
        if ban_t is not None:
            lg[:, ban_t] = -1e9
        nxt = lg.argmax(dim=-1)
        del op
        gs: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        for stp in range(max_new_tokens):
            stoks = nxt.tolist()
            all_d = True
            for bi in range(B):
                if not done[bi]:
                    t = stoks[bi]
                    gs[bi].append(t)
                    if t in eos_set:
                        done[bi] = True
                    else:
                        all_d = False
            if all_d or stp == max_new_tokens - 1:
                break
            msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
            past = op.past_key_values
            lg = op.logits[:, -1, :].float()
            if ban_t is not None:
                lg[:, ban_t] = -1e9
            nxt = lg.argmax(dim=-1)
            del op
        all_g.extend(gs)

    hits: List[int] = []
    strict_hits: List[int] = []
    for g_ids, gold in zip(all_g, golds):
        txt = decode_fn(g_ids)
        pred = extract_pred_num(txt)
        ok = int(pred is not None and norm_num(pred) == gold)
        hits.append(ok)
        has_hash = "####" in txt
        strict_hits.append(int(ok and has_hash))
    return {
        "n": len(hits),
        "acc_pct": round(float(np.mean(hits) * 100.0), 2),
        "strict_hash_pct": round(float(np.mean(strict_hits) * 100.0), 2),
        "hits": hits,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast sanity test (n=10 GSM8K, n=10 HotpotQA)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t_all = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _token_str_map_fixed, decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.experiment_utils import GSM_PROMPT_FMT, load_full_gsm8k_1319
    from core.eval_harness import extract_gsm8k_gold, norm_num
    from core.tokenizer_utils import _get_single_digit_map
    from exact_weight_and_nonmath import build_hotpot_gold_context, compute_squad_em_f1, detect_mid_word_truncation_en, extract_hotpot_first_line
    from omp_and_hotpot_retention import compute_iterative_omp_matrix, load_zero_hotpot_calibration_320
    from normcap_dial_and_projdigit import _build_orthonormal_basis_from_rows, zero_oracle_proj_out_U
    from core.tokenizer_utils import is_pure_english_lexical_word

    results: Dict = {}
    if not args.smoke and OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
    E_base_cpu = mod.get_input_embeddings().weight.detach().clone().cpu()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()

    # =========================================================================
    # PART 1: FULL GSM8K (n=1,319) ZERO-BIAS VERIFICATION ON LLAMA-3.1-8B
    # =========================================================================
    if args.smoke or not results.get("gsm8k_full_1319", {}).get("_done"):
        t0 = time.time()
        print("\n" + "=" * 76, flush=True)
        print("PART 1: GSM8K FULL TEST SET (n=1,319) VERIFICATION — LLAMA-3.1-8B", flush=True)
        print("=" * 76, flush=True)
        gsm_all = load_full_gsm8k_1319()
        n_g = 10 if args.smoke else len(gsm_all)
        bs_g = 10 if args.smoke else 125
        gsm_sub = gsm_all[:n_g]
        p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_sub]
        g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_sub]
        enc_gsm = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
        dec_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)

        # Multi-digit tokens to ban in exact-weight output split (2+ digit ASCII numbers)
        ban_md = [tid for tid, s in surf_map.items() if s and s.isascii() and s.isdigit() and len(s) >= 2]
        ban_md_t = torch.tensor(ban_md, dtype=torch.long, device=device)

        # 1a. Exact-Weight Native vs Output-Only Split
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
        r_nat = _generate_masked_gsm8k(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=bs_g)
        r_out = _generate_masked_gsm8k(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=ban_md_t, bs=bs_g)
        mc_nat_out = _paired_mcnemar_exact(r_nat["hits"], r_out["hits"])
        sb_nat = _slice_bias_check(r_nat["hits"], min(250, n_g))
        sb_out = _slice_bias_check(r_out["hits"], min(250, n_g))
        print(
            f"  [GSM8K n={n_g} Exact 2x2] Native={r_nat['acc_pct']:.2f}% (prefix250={sb_nat.get('prefix_pct')}, rem={sb_nat.get('remainder_pct')}, Fisher p={sb_nat.get('fisher_p_two_sided', 1.0):.3f}) | "
            f"OutSplit={r_out['acc_pct']:.2f}% (prefix250={sb_out.get('prefix_pct')}, rem={sb_out.get('remainder_pct')}, Fisher p={sb_out.get('fisher_p_two_sided', 1.0):.3f}) | "
            f"Drop={mc_nat_out['diff_pp']:+.2f}pp (W-L={mc_nat_out['wins']}-{mc_nat_out['losses']}, p={mc_nat_out['mcnemar_p']:.2e})",
            flush=True,
        )

        # 1b. Zero-Oracle OLMo-2 OMP-16 Raw vs ProjDigit (full GSM8K n=1,319)
        sd_b = _get_single_digit_map(tok, Vb)
        U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[[sd_b[d] for d in range(10) if d in sd_b]])
        num_ids = [tid for tid, s in surf_map.items() if s and s.isascii() and s.isdigit() and 2 <= len(s) <= 3][:1100]
        cnt_lex: Counter = Counter()
        for it in gsm_all[250:550]:
            for tid in tok.encode(it["question"] + "\n" + it["answer"], add_special_tokens=False):
                if tid < Vlim and is_pure_english_lexical_word(surf_map.get(tid, ""), min_letters=3):
                    cnt_lex[tid] += 1
        lex_ids = [tid for tid, _ in cnt_lex.most_common(1100)]
        excl_all = set(num_ids) | set(lex_ids)

        olmo_p = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
        olmo_tok = AutoTokenizer.from_pretrained(olmo_p, local_files_only=LOCAL_FILES_ONLY)
        olmo_mod = AutoModelForCausalLM.from_pretrained(olmo_p, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
        E_olmo = olmo_mod.get_input_embeddings().weight.detach().float().cpu()
        del olmo_mod
        clear_mem()

        b_map = _token_str_map_fixed(tok, E_base_cpu.shape[0])
        o_map = _token_str_map_fixed(olmo_tok, E_olmo.shape[0])
        sh_strs = [s for s in o_map if s in b_map and b_map[s] not in excl_all]
        sh_o = torch.tensor([o_map[s] for s in sh_strs], dtype=torch.long)
        sh_b = torch.tensor([b_map[s] for s in sh_strs], dtype=torch.long)
        Y_list = []
        for bid in num_ids:
            s = surf_map[bid]
            if s in o_map:
                Y_list.append(E_olmo[o_map[s]])
            else:
                oids = olmo_tok.encode(s, add_special_tokens=False) or [0]
                Y_list.append(E_olmo[oids].mean(dim=0))
        M_omp_raw, _, aud_omp = compute_iterative_omp_matrix(
            torch.stack(Y_list, dim=0), E_olmo[sh_o], E_base_cpu[sh_b].float(), None, device, k_omp=16
        )
        med_norm = float(E_base_cpu[sh_b].float().norm(dim=-1).median().item())
        M_omp_nm = F.normalize(M_omp_raw.float(), dim=-1) * med_norm
        M_omp_proj = zero_oracle_proj_out_U(M_omp_nm, U_digit)
        del E_olmo, olmo_tok
        clear_mem()

        num_t = torch.tensor(num_ids, dtype=torch.long, device=device)
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[num_t] = M_omp_nm.to(device=device, dtype=dtype)
        r_raw = _generate_masked_gsm8k(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=bs_g)

        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[num_t] = M_omp_proj.to(device=device, dtype=dtype)
        r_proj = _generate_masked_gsm8k(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=bs_g)
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)

        mc_proj = _paired_mcnemar_exact(r_proj["hits"], r_raw["hits"])
        sb_raw = _slice_bias_check(r_raw["hits"], min(250, n_g))
        sb_proj = _slice_bias_check(r_proj["hits"], min(250, n_g))
        print(
            f"  [GSM8K n={n_g} Zero-Oracle OMP] Raw={r_raw['acc_pct']:.2f}% (prefix250={sb_raw.get('prefix_pct')}, rem={sb_raw.get('remainder_pct')}, Fisher p={sb_raw.get('fisher_p_two_sided', 1.0):.3f}) | "
            f"ProjDigit={r_proj['acc_pct']:.2f}% (prefix250={sb_proj.get('prefix_pct')}, rem={sb_proj.get('remainder_pct')}, Fisher p={sb_proj.get('fisher_p_two_sided', 1.0):.3f}) | "
            f"Gain={mc_proj['diff_pp']:+.2f}pp (W-L={mc_proj['wins']}-{mc_proj['losses']}, 95% CI={mc_proj['boot_95ci_pp']}, p={mc_proj['mcnemar_p']:.2e})",
            flush=True,
        )

        results["gsm8k_full_1319"] = {
            "model": "Llama-3.1-8B-Instruct",
            "n_items": n_g,
            "bs": bs_g,
            "n_banned_multidigit": len(ban_md),
            "omp_audit": aud_omp,
            "native": {k: v for k, v in r_nat.items() if k != "hits"} | {"slice_bias": sb_nat},
            "output_split": {k: v for k, v in r_out.items() if k != "hits"} | {"slice_bias": sb_out},
            "mcnemar_native_vs_output": mc_nat_out,
            "omp16_raw": {k: v for k, v in r_raw.items() if k != "hits"} | {"slice_bias": sb_raw},
            "omp16_projdigit": {k: v for k, v in r_proj.items() if k != "hits"} | {"slice_bias": sb_proj},
            "mcnemar_projdigit_vs_raw": mc_proj,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        if not args.smoke:
            _save(results)

    # =========================================================================
    # PART 2: SCALED OPEN-DOMAIN HOTPOTQA (n=500) — REAL MISTRAL-32K MASK
    # =========================================================================
    if args.smoke or not results.get("hotpotqa_500", {}).get("_done"):
        t0 = time.time()
        print("\n" + "=" * 76, flush=True)
        print("PART 2: SCALED HOTPOTQA (n=500) EXPECTED MASS — REAL MISTRAL-32K MASK", flush=True)
        print("=" * 76, flush=True)
        items_all, hp_meta = _stage_hotpot_500()
        n_hp = 10 if args.smoke else len(items_all)
        bs_hp = 10 if args.smoke else 50
        items = items_all[:n_hp]
        golds = [it["answer"].strip() for it in items]

        user_msgs, idx_len5 = [], []
        for i, it in enumerate(items):
            ctx = build_hotpot_gold_context(it)
            q = it["question"].strip()
            a = golds[i]
            user_msgs.append(
                "Read the passages and answer the question with ONLY the exact short answer "
                "(a name, phrase, year, yes, or no). Do not include any explanation or extra words.\n\n"
                f"Passages:\n{ctx}\n\n"
                f"Question: {q}"
            )
            is_yn = a.lower() in ("yes", "no")
            has_dig = any(ch.isdigit() for ch in a)
            if not is_yn and not has_dig and any(len(w) >= 5 and w.isalpha() for w in re.findall(r"[A-Za-z]+", a)):
                idx_len5.append(i)

        cal_docs, cal_meta = load_zero_hotpot_calibration_320(items, corpus_jsonl=DEFAULT_CORPUS)
        print(f"  [HotpotQA n={n_hp}] meta={hp_meta} | ent_len5={len(idx_len5)} | cal={cal_meta}", flush=True)

        mistral_path = resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3")
        mistral_tok = AutoTokenizer.from_pretrained(mistral_path, local_files_only=LOCAL_FILES_ONLY)
        mistral_surfs = {
            s for tid in range(len(mistral_tok))
            if (s := decode_piece_surface_fixed(mistral_tok, tid)) and "\ufffd" not in s
        }
        del mistral_tok

        special_ids = set(tok.all_special_ids)
        ban_real_mistral = []
        for tid, s in surf_map.items():
            if tid in special_ids or not s or "\ufffd" in s or not s.isascii():
                continue
            core = s[1:] if s.startswith(" ") else s
            if len(core) >= 2 and core.isalpha() and (s not in mistral_surfs):
                ban_real_mistral.append(tid)
        ban_set_all = set(ban_real_mistral)
        delta_t = torch.tensor(ban_real_mistral, dtype=torch.long, device=device)

        # Score calibration stream
        enc_cal = [tok.encode(d, add_special_tokens=True)[:256] for d in cal_docs]
        exp_mass = torch.zeros(len(ban_real_mistral), dtype=torch.float64, device=device)
        top1_cnt = torch.zeros(Vb, dtype=torch.long, device=device)
        corp_cnt: Counter = Counter()
        for x in enc_cal:
            for tid in x[1:]:
                if tid in ban_set_all:
                    corp_cnt[tid] += 1

        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            for s0 in range(0, len(enc_cal), 16):
                ch = enc_cal[s0 : s0 + 16]
                ml = max(len(x) for x in ch)
                inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, : len(x)] = 1
                logits = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                valid = msk[:, 1:]
                probs = F.softmax(logits, dim=-1)
                p_del = probs.index_select(-1, delta_t) * valid.float().unsqueeze(-1)
                exp_mass += p_del.sum(dim=(0, 1)).double()
                t1 = logits.argmax(dim=-1)[valid.bool()]
                top1_cnt.scatter_add_(0, t1, torch.ones_like(t1))
                del logits, probs, p_del

        exp_mass_cpu = exp_mass.cpu().tolist()
        top1_cpu = top1_cnt.cpu().tolist()
        rng_tb = random.Random(42)
        tie_r = {tid: rng_tb.random() for tid in ban_real_mistral}
        rank_expmass = [tid for _, _, tid in sorted([(-sc, tie_r[tid], tid) for tid, sc in zip(ban_real_mistral, exp_mass_cpu)])]
        rank_top1 = [tid for _, _, tid in sorted([(-top1_cpu[tid], tie_r[tid], tid) for tid in ban_real_mistral])]
        rank_corpus = [tid for _, _, tid in sorted([(-corp_cnt[tid], tie_r[tid], tid) for tid in ban_real_mistral])]

        # Exact missing gold-entity token coverage audit across all n_hp items
        gold_missing_tokens: Set[int] = set()
        for g in golds:
            for tid in tok.encode(" " + g, add_special_tokens=False):
                if tid in ban_set_all:
                    gold_missing_tokens.add(tid)
        top3k_em = set(rank_expmass[:3000])
        top3k_t1 = set(rank_top1[:3000])
        top3k_cp = set(rank_corpus[:3000])
        cov_stats = {
            "n_unique_missing_gold_tokens": len(gold_missing_tokens),
            "expmass_3k_hits": len(gold_missing_tokens & top3k_em),
            "expmass_3k_cov_pct": round(100.0 * len(gold_missing_tokens & top3k_em) / max(1, len(gold_missing_tokens)), 2),
            "top1_3k_cov_pct": round(100.0 * len(gold_missing_tokens & top3k_t1) / max(1, len(gold_missing_tokens)), 2),
            "corpus_3k_cov_pct": round(100.0 * len(gold_missing_tokens & top3k_cp) / max(1, len(gold_missing_tokens)), 2),
        }
        print(f"  [Gold Coverage n={n_hp}] {cov_stats}", flush=True)

        enc_nat = [
            tok.encode(
                tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True),
                add_special_tokens=False,
            )
            for msg in user_msgs
        ]

        @torch.no_grad()
        def _eval_hp(retained_ids: Optional[Set[int]]) -> Tuple[Dict, List[int]]:
            if retained_ids is None:
                ban_t = None
            else:
                rem = sorted(ban_set_all - retained_ids)
                ban_t = torch.tensor(rem, dtype=torch.long, device=device) if rem else None
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_nat), bs_hp):
                ch = enc_nat[s0 : s0 + bs_hp]
                B = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
                past = op.past_key_values
                lg = op.logits[:, -1, :].float()
                if ban_t is not None:
                    lg[:, ban_t] = -1e9
                nxt = lg.argmax(dim=-1)
                del op
                gs: List[List[int]] = [[] for _ in range(B)]
                done = [False] * B
                has_c = [False] * B
                for stp in range(32):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(B):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            s_t = surf_map.get(t, "")
                            if t in eos_set or ("\n" in s_t and has_c[bi]):
                                done[bi] = True
                            else:
                                if s_t.strip():
                                    has_c[bi] = True
                                all_d = False
                    if all_d or stp == 31:
                        break
                    msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                    past = op.past_key_values
                    lg = op.logits[:, -1, :].float()
                    if ban_t is not None:
                        lg[:, ban_t] = -1e9
                    nxt = lg.argmax(dim=-1)
                    del op
                all_g.extend(gs)

            preds = [extract_hotpot_first_line(tok.decode(g, skip_special_tokens=True)) for g in all_g]
            em_h, f1s, truncs = [], [], []
            for p, g in zip(preds, golds):
                em, f1, _, _ = compute_squad_em_f1(p, g)
                em_h.append(int(em))
                f1s.append(float(f1))
                truncs.append(int(detect_mid_word_truncation_en(p, g, min_word_len=5)))
            ent_em = [em_h[i] for i in idx_len5]
            return {
                "all_em_pct": round(float(np.mean(em_h) * 100.0), 2),
                "all_f1_pct": round(float(np.mean(f1s) * 100.0), 2),
                "ent_em_pct": round(float(np.mean(ent_em) * 100.0), 2) if ent_em else 0.0,
                "trunc_pct": round(float(np.mean(truncs) * 100.0), 2),
                "slice_bias_150": _slice_bias_check(em_h, min(150, n_hp)),
            }, em_h

        arms_hp, hits_hp = {}, {}
        for aname, rset in [
            ("native", None),
            ("strict_b0", set()),
            ("corpus_3k", top3k_cp),
            ("top1_3k", top3k_t1),
            ("expmass_3k", top3k_em),
        ]:
            rec, hs = _eval_hp(rset)
            arms_hp[aname] = rec
            hits_hp[aname] = hs
            print(
                f"  [HotpotQA n={n_hp} | {aname:11s}] EM={rec['all_em_pct']:5.2f}% F1={rec['all_f1_pct']:5.2f}% "
                f"EntEM={rec['ent_em_pct']:5.2f}% Trunc={rec['trunc_pct']:4.1f}% | "
                f"p150={rec['slice_bias_150'].get('prefix_pct')}% rem={rec['slice_bias_150'].get('remainder_pct')}%",
                flush=True,
            )

        mc_hp = {
            "native_vs_strict": _paired_mcnemar_exact(hits_hp["native"], hits_hp["strict_b0"]),
            "expmass3k_vs_strict": _paired_mcnemar_exact(hits_hp["expmass_3k"], hits_hp["strict_b0"]),
            "top1_3k_vs_strict": _paired_mcnemar_exact(hits_hp["top1_3k"], hits_hp["strict_b0"]),
            "expmass3k_vs_top1_3k": _paired_mcnemar_exact(hits_hp["expmass_3k"], hits_hp["top1_3k"]),
        }
        print(
            f"  [HotpotQA n={n_hp} McNemar] Nat-Str={mc_hp['native_vs_strict']['diff_pp']:+.2f}pp (p={mc_hp['native_vs_strict']['mcnemar_p']:.2e}) | "
            f"EMass3k-Str={mc_hp['expmass3k_vs_strict']['diff_pp']:+.2f}pp (W-L={mc_hp['expmass3k_vs_strict']['wins']}-{mc_hp['expmass3k_vs_strict']['losses']}, p={mc_hp['expmass3k_vs_strict']['mcnemar_p']:.4f}) | "
            f"EMass3k-Top1={mc_hp['expmass3k_vs_top1_3k']['diff_pp']:+.2f}pp (p={mc_hp['expmass3k_vs_top1_3k']['mcnemar_p']:.4f})",
            flush=True,
        )

        results["hotpotqa_500"] = {
            "model": "Llama-3.1-8B-Instruct",
            "n_items": n_hp,
            "n_len5_entity": len(idx_len5),
            "n_banned_mistral": len(ban_real_mistral),
            "hp_meta": hp_meta,
            "cal_meta": cal_meta,
            "gold_coverage": cov_stats,
            "arms": arms_hp,
            "mcnemar": mc_hp,
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        if not args.smoke:
            _save(results)

    print(f"\nALL DONE in {(time.time() - t_all)/60.0:.2f} min! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
