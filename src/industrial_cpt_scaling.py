#!/usr/bin/env python3
"""
Multi-Seed CPT Replication & Web-Heavy vs. Math-Heavy Scaling Audit
============================================================================================
Evaluates multi-seed continual pretraining (CPT) replication and 25M-100M token scaling:

  Part A (`multiseed`, ~25 min): 3-Seed Cross-Model Zero-Oracle ProjDigit CPT
    - Llama-3.2-3B-Instruct + OLMo-2 OMP-16 (1,100 multi-digit rows, zero oracle E_ex)
    - Runs seeds 2028 & 2029 (independent shuffled decontaminated streams, 0 -> 5M tokens,
      checkpoints: 0M, 1M, 2M, 5M) to pair with seed=2027 (39.6% vs 46.4% at 5M)
      -> 3-seed mean +/- std and pooled n=750 paired McNemar.

  Part B (`web_vs_math`, ~55 min): Per-Token Update Scaling (Math-Heavy vs. 95% Web Mix)
    - Same Llama-3.2-3B-Instruct + OLMo-2 OMP-16 (Raw OMP-16 vs Zero-Oracle ProjDigit)
    - Compares two corpus mixes up to 25M unique decontaminated tokens (checkpoints:
      0M, 1M, 2M, 5M, 10M, 25M) with exact per-token occurrence & gradient-step tracking:
        (i)  Math-heavy mix (55M mixed corpus: high numeric token frequency)
        (ii) General-domain mix (95% FineWeb-Edu web prose + 5% math: 5-10x sparser updates)
    - Tracks cumulative per-token gradient updates N_upd(t) to test persistence under
      sparse general-domain CPT streams.

  Part C (`phi4_multiseed`, ~25 min): 3-Seed Phi-4-mini 3.8B Warm-Start CPT
    - Phi-4-mini-Instruct matched-cosine Blend-50 (Natural vs Shared-Haar Rotated, 0 -> 2M,
      checkpoints: 0M, 0.5M, 1M, 2M) across seeds 2028 & 2029 (paired with seed=2027).

  Part D (`llama1b_100m`, ~35 min): Long-Horizon 100M-Token Strict-Donor CPT (Llama-3.2-1B -> Qwen2.5Tok)
    - Full-parameter strict-donor CPT on Llama-3.2-1B-Instruct -> Qwen2.5Tok across
      0M, 2M, 5M, 10M, 25M, 50M, 100M tokens tracking GSM8K, 3-digit copy, OOD 4d/dec/neg,
      and multi-step over-extension rate.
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

from core.eval_harness import extract_pred_num
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, norm_num
from cpt_bridge import (
    build_shared_haar_rotated_matrix,
    eval_gsm8k_detailed,
    eval_single_step_digit_probe,
    make_digit_copy_and_ood_probes,
    run_chunked_cpt_loop,
)
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem, compute_iterative_omp_matrix
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    zero_oracle_proj_out_U,
)

OUT_JSON = OUT_DIR / "industrial_cpt_scaling_results.json"
CORPUS_55M = Path(os.environ.get("CPT_CORPUS_PATH", str(ROOT.parent / "data" / "cpt_corpus_mixed_55m.jsonl")))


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


def build_shuffled_cpt_stream(
    tok,
    target_tokens: int,
    seed: int = 2027,
    mix_mode: str = "mixed",
    corpus_path: Path = CORPUS_55M,
) -> Dict:
    """
    Build deterministic CPT token stream from decontaminated 55M corpus:
      - 'mixed':          original mixed corpus (web + math + code), shuffled by `seed`
      - 'industrial_web': 95% web prose + 5% math/code by doc sampling (realistic general-domain!)
      - 'pure_web':       100% FineWeb-Edu web prose (extreme natural frequency!)
    """
    orig_docs, web_docs, math_docs, code_docs = [], [], [], []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            txt = d.get("text", "")
            if not txt:
                continue
            orig_docs.append(txt)
            src = d.get("src", "web")
            if src == "web":
                web_docs.append(txt)
            elif src == "math":
                math_docs.append(txt)
            else:
                code_docs.append(txt)

    rng = random.Random(seed)
    if mix_mode == "mixed":
        all_docs = list(orig_docs)
        if seed != 2027:
            rng.shuffle(all_docs)
    elif mix_mode == "industrial_web":
        # 95% web, 4% math, 1% code (by token weight; note web docs are ~4x longer than math docs!)
        # 1 web doc (~530 words) vs 1 math doc (~140 words) -> 10 web docs (~5300w) : 2 math docs (~280w) ≈ 95% : 5%!
        rng.shuffle(web_docs)
        rng.shuffle(math_docs)
        rng.shuffle(code_docs)
        all_docs = []
        wi, mi, ci = 0, 0, 0
        while wi < len(web_docs):
            all_docs.extend(web_docs[wi : wi + 10])
            wi += 10
            if mi < len(math_docs):
                all_docs.extend(math_docs[mi : mi + 2])
                mi += 2
            if ci < len(code_docs) and (wi // 10) % 4 == 0:
                all_docs.append(code_docs[ci])
                ci += 1
    elif mix_mode == "pure_web":
        rng.shuffle(web_docs)
        all_docs = web_docs
    else:
        raise ValueError(mix_mode)

    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 0
    need_tokens = target_tokens + 8192
    unique_pass: List[int] = []
    for txt in all_docs:
        unique_pass.extend(tok.encode(txt, add_special_tokens=False))
        unique_pass.append(eos_id)
        if len(unique_pass) >= need_tokens:
            break

    n_unique = len(unique_pass)
    stream = list(unique_pass)
    while len(stream) < need_tokens and unique_pass:
        stream.extend(unique_pass)
    stream = stream[:need_tokens]
    epochs = round(target_tokens / max(1, n_unique), 3)
    print(f"  [Stream] mix={mix_mode} seed={seed} target={target_tokens:,} padded={len(stream):,} unique={n_unique:,} epochs={epochs}", flush=True)
    return {
        "tokens": stream,
        "mix_mode": mix_mode,
        "seed": seed,
        "unique_tokens": n_unique,
        "epochs": epochs,
    }


def compute_exact_token_update_stats(
    stream: List[int],
    target_ids: List[int],
    ckpt_tokens: int,
    eff_bs_tokens: int = 65536,
) -> Dict[str, float]:
    """
    Compute EXACT cumulative occurrences and optimizer gradient-step hits for every
    token in `target_ids` across `stream[:ckpt_tokens]`.
    """
    if ckpt_tokens <= 0:
        return {
            "median_occ": 0.0,
            "mean_occ": 0.0,
            "median_opt_steps": 0.0,
            "mean_opt_steps": 0.0,
            "pct_untouched": 100.0,
            "total_occ_all_targets": 0,
        }
    tset = set(target_ids)
    occ = Counter()
    step_hits = Counter()
    sub = stream[:ckpt_tokens]
    n_steps = math.ceil(len(sub) / eff_bs_tokens)
    for st in range(n_steps):
        chunk = sub[st * eff_bs_tokens : (st + 1) * eff_bs_tokens]
        seen_in_step = set()
        for tid in chunk:
            if tid in tset:
                occ[tid] += 1
                seen_in_step.add(tid)
        for tid in seen_in_step:
            step_hits[tid] += 1

    occ_arr = np.array([occ.get(t, 0) for t in target_ids], dtype=np.float64)
    st_arr = np.array([step_hits.get(t, 0) for t in target_ids], dtype=np.float64)
    return {
        "median_occ": round(float(np.median(occ_arr)), 2),
        "mean_occ": round(float(np.mean(occ_arr)), 2),
        "p90_occ": round(float(np.percentile(occ_arr, 90)), 2),
        "median_opt_steps": round(float(np.median(st_arr)), 2),
        "mean_opt_steps": round(float(np.mean(st_arr)), 2),
        "pct_untouched": round(float(np.mean(occ_arr == 0) * 100.0), 2),
        "total_occ_all_targets": int(occ_arr.sum()),
    }


def build_olmo2_to_llama32_omp16_num_rows(tok_l32, E_base_cpu: torch.Tensor, num_ids: List[int], device: torch.device) -> Tuple[torch.Tensor, Dict]:
    """Build EXACT zero-oracle cross-model OLMo-2 -> Llama-3.2-3B OMP-16 matrix for 1,100 multi-digit rows."""
    dp = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
    tok_d = AutoTokenizer.from_pretrained(dp, local_files_only=LOCAL_FILES_ONLY)
    mod_d = AutoModelForCausalLM.from_pretrained(dp, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_d = mod_d.get_input_embeddings().weight.detach().float().cpu()
    del mod_d
    clear_mem()

    num_set = set(num_ids)
    Vlim_b = min(E_base_cpu.shape[0], len(tok_l32))
    Vlim_d = min(E_d.shape[0], len(tok_d))

    b_surf: Dict[str, int] = {}
    for tid in range(Vlim_b):
        s = decode_piece_surface_fixed(tok_l32, tid)
        if s and s not in b_surf:
            b_surf[s] = tid
    d_surf: Dict[str, int] = {}
    for tid in range(Vlim_d):
        s = decode_piece_surface_fixed(tok_d, tid)
        if s and s not in d_surf:
            d_surf[s] = tid

    sh_b, sh_d = [], []
    for s, btid in b_surf.items():
        if btid in num_set:
            continue
        dtid = d_surf.get(s)
        if dtid is not None:
            sh_b.append(btid)
            sh_d.append(dtid)

    q_d = []
    for btid in num_ids:
        s = decode_piece_surface_fixed(tok_l32, btid)
        dtid = d_surf[s]
        q_d.append(dtid)

    A_d = E_d[sh_d]
    A_b = E_base_cpu[sh_b]
    Y_q = E_d[q_d]
    M_raw, _, omp_audit = compute_iterative_omp_matrix(Y_q, A_d, A_b, None, device, k_omp=16)
    # Zero-oracle median base norm scaling (matching normcap_dial_and_projdigit.py & phi4_projdigit_and_math500.py)
    med_norm = float(E_base_cpu.norm(dim=-1).median().item())
    M_raw = F.normalize(M_raw, dim=-1) * med_norm
    omp_audit["med_base_norm"] = round(med_norm, 5)
    omp_audit["n_shared_anchors"] = len(sh_b)
    return M_raw, omp_audit


def run_llama32_omp_cpt_pair(
    mp_l32: str,
    tok_l32,
    num_ids: List[int],
    U_digit: torch.Tensor,
    M_raw: torch.Tensor,
    M_proj: torch.Tensor,
    p_gsm: List[str],
    g_gsm: List[str],
    stream_info: Dict,
    ckpts: List[int],
    device: torch.device,
    dtype: torch.dtype,
    arm_tag_prefix: str,
    store: Dict,
    save_fn,
    bs_eval: int = 125,
) -> None:
    """Run paired Raw OMP-16 vs Zero-Oracle ProjDigit full-parameter CPT on identical token stream."""
    stream = stream_info["tokens"]
    tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)

    # Precompute exact per-token update stats for every checkpoint
    upd_by_ckpt = {str(c): compute_exact_token_update_stats(stream, num_ids, c, eff_bs_tokens=65536) for c in ckpts}
    store["stream_meta"] = {k: v for k, v in stream_info.items() if k != "tokens"}
    store["token_updates_by_ckpt"] = upd_by_ckpt
    save_fn()

    arms = [("raw_omp16", M_raw), ("proj_digit", M_proj)]
    for arm_name, M_init in arms:
        arm_dict = store.setdefault(arm_name, {})
        if arm_dict.get("_done") and all(str(c) in arm_dict.get("checkpoints", {}) for c in ckpts):
            print(f"  [SKIP] {arm_tag_prefix}/{arm_name} already done.", flush=True)
            continue
        arm_dict["_done"] = False

        print(f"\n  >>> Running {arm_tag_prefix} | {arm_name} | max_ckpt={max(ckpts):,}", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        # Untie lm_head cleanly before swapping E_in (matching cpt_bridge.py protocol).
        if getattr(mod.config, "tie_word_embeddings", False) or (
            mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr()
        ):
            mod.lm_head.weight = torch.nn.Parameter(mod.get_input_embeddings().weight.detach().clone())
            mod.config.tie_word_embeddings = False

        Vb = mod.get_input_embeddings().weight.shape[0]
        eos_l = _get_all_base_eos_ids(mod, tok_l32, Vb)
        eos_set = set(eos_l)
        pad_id = tok_l32.pad_token_id if isinstance(tok_l32.pad_token_id, int) else eos_l[0]

        with torch.no_grad():
            mod.get_input_embeddings().weight[tid_t] = M_init.to(device=device, dtype=dtype)

        ck_store = arm_dict.setdefault("checkpoints", {})
        enc_prompts = [tok_l32.encode(p, add_special_tokens=True) for p in p_gsm]

        def _do_eval(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            with torch.no_grad():
                cur_rows = mod.get_input_embeddings().weight[tid_t].detach().float().cpu()
                e_dig = energy_in_subspace_raw(cur_rows, U_digit)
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
                    bs=bs_eval,
                )
            u_st = upd_by_ckpt.get(str(ck_tok), {})
            ck_store[str(ck_tok)] = {
                "tokens": ck_tok,
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev.get("strict_hash_pct"),
                "over_ext_pct": ev.get("over_ext_pct"),
                "E_dig": round(e_dig, 5),
                "mean_loss": round(mean_loss, 4),
                "elapsed_min": round(elapsed_min, 2),
                "med_opt_steps_per_num": u_st.get("median_opt_steps", 0.0),
                "med_occ_per_num": u_st.get("median_occ", 0.0),
                "pct_untouched_num": u_st.get("pct_untouched", 100.0),
                "hits": ev["hits"],
            }
            print(
                f"    [{arm_tag_prefix} | {arm_name} | {ck_tok/1e6:5.1f}M] "
                f"acc={ev['acc_pct']:5.1f}% | E_dig={e_dig:.4f} | "
                f"med_upd={u_st.get('median_opt_steps',0):.1f} steps ({u_st.get('median_occ',0):.1f} occ, untch={u_st.get('pct_untouched',0):.1f}%) | "
                f"loss={mean_loss:.3f} ({elapsed_min:.1f}m)",
                flush=True,
            )
            save_fn()
            mod.train()
            if hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Evaluate 0M before training
        _do_eval(0, 0.0, 0.0)
        nonzero_ckpts = [c for c in ckpts if c > 0]
        if nonzero_ckpts:
            run_chunked_cpt_loop(
                mod=mod,
                stream=stream,
                token_checkpoints=nonzero_ckpts,
                eval_cb=_do_eval,
                device=device,
                lr=2e-5,
                seq_len=1024,
                micro_bs=8,
                grad_accum=8,
                train_mode="full",
            )
        arm_dict["_done"] = True
        save_fn()
        del mod
        clear_mem()

    # Compute exact paired McNemar at every checkpoint
    mcn = {}
    for c in ckpts:
        k = str(c)
        ha = store["proj_digit"]["checkpoints"][k]["hits"]
        hb = store["raw_omp16"]["checkpoints"][k]["hits"]
        mcn[k] = _paired_mcnemar_exact(ha, hb)
        print(
            f"  [PAIRED {arm_tag_prefix} @ {c/1e6:.1f}M] ProjDigit={mcn[k]['acc_a_pct']}% vs Raw={mcn[k]['acc_b_pct']}% "
            f"(diff={mcn[k]['diff_pp']:+.1f}pp, p={mcn[k]['mcnemar_p']:.4g}, CI={mcn[k]['boot_95ci_pp']})",
            flush=True,
        )
    store["paired_mcnemar_proj_vs_raw"] = mcn
    store["_done"] = True
    save_fn()


def run_phi4_multiseed_warmstart(
    results: Dict,
    p_gsm: List[str],
    g_gsm: List[str],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Part C: 3-seed Phi-4-mini matched-cosine Natural vs Shared-Haar Rotated (0 -> 2M, seeds 2028 & 2029)."""
    block = results.setdefault("phi4_multiseed", {})
    if block.get("_done"):
        print("[SKIP] phi4_multiseed already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Phi-4-mini 3.8B Multi-Seed Warm-Start CPT (seeds 2028, 2029; 0 -> 2M)", flush=True)
    print("=" * 78, flush=True)

    mp_p4 = resolve_model_id("microsoft/Phi-4-mini-instruct")
    tok_p4 = AutoTokenizer.from_pretrained(mp_p4, local_files_only=LOCAL_FILES_ONLY)
    mod0 = AutoModelForCausalLM.from_pretrained(mp_p4, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
    E_base = mod0.get_input_embeddings().weight.detach().float().cpu().clone()
    Vb = E_base.shape[0]
    Vlim = min(Vb, len(tok_p4))
    del mod0
    clear_mem()

    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok_p4, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    sd_ids = [tok_p4.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = _build_orthonormal_basis_from_rows(E_base[sd_ids])

    # Build exact Blend-50 FVT-Mean on Phi-4-mini (matches Table 12D cos ~ 0.972!)
    E_gt = E_base[num_ids]
    M_fvt = torch.zeros_like(E_gt)
    for i, tid in enumerate(num_ids):
        s = decode_piece_surface_fixed(tok_p4, tid)
        d_rows = torch.stack([E_base[tok_p4.encode(ch, add_special_tokens=False)[0]] for ch in s], dim=0)
        M_fvt[i] = d_rows.mean(dim=0)
    norms = E_gt.norm(dim=-1, keepdim=True)
    M_blend_nat = F.normalize(0.5 * F.normalize(E_gt, dim=-1) + 0.5 * F.normalize(M_fvt, dim=-1), dim=-1) * norms
    cos_b = float(F.cosine_similarity(M_blend_nat, E_gt, dim=-1).mean().item())
    block["cos_blend50"] = round(cos_b, 4)
    block["n_num_ids"] = len(num_ids)
    print(f"  [EXP] Phi-4-mini Blend-50 n={len(num_ids)}, cos={cos_b:.4f}", flush=True)

    ckpts = [0, 500_000, 1_000_000, 2_000_000]
    enc_prompts = [tok_p4.encode(p, add_special_tokens=True) for p in p_gsm]
    tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)

    for seed in [2028, 2029]:
        s_store = block.setdefault(f"seed_{seed}", {})
        if s_store.get("_done"):
            print(f"  [SKIP] phi4_multiseed seed_{seed} already done.", flush=True)
            continue
        M_rot, rot_audit = build_shared_haar_rotated_matrix(E_gt, M_blend_nat, seed=seed)
        s_store["rot_audit"] = rot_audit
        stream_info = build_shuffled_cpt_stream(tok_p4, target_tokens=2_000_000, seed=seed, mix_mode="mixed")
        stream = stream_info["tokens"]

        for arm_name, M_init in [("natural", M_blend_nat), ("rotated", M_rot)]:
            a_dict = s_store.setdefault(arm_name, {})
            if a_dict.get("_done"):
                continue
            print(f"\n  >>> [EXP] Phi-4-mini seed={seed} | {arm_name}", flush=True)
            mod = AutoModelForCausalLM.from_pretrained(mp_p4, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
            if getattr(mod.config, "tie_word_embeddings", False) or (
                mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr()
            ):
                mod.lm_head.weight = torch.nn.Parameter(mod.get_input_embeddings().weight.detach().clone())
                mod.config.tie_word_embeddings = False
            eos_l = _get_all_base_eos_ids(mod, tok_p4, Vb)
            eos_set = set(eos_l)
            pad_id = tok_p4.pad_token_id if isinstance(tok_p4.pad_token_id, int) else eos_l[0]
            with torch.no_grad():
                mod.get_input_embeddings().weight[tid_t] = M_init.to(device=device, dtype=dtype)

            ck_store = a_dict.setdefault("checkpoints", {})

            def _ev_p4(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
                mod.eval()
                if hasattr(mod, "gradient_checkpointing_disable"):
                    mod.gradient_checkpointing_disable()
                with torch.no_grad():
                    ev = eval_gsm8k_detailed(
                        mod=mod,
                        enc_prompts=enc_prompts,
                        raw_prompts=p_gsm,
                        golds=g_gsm,
                        decode_fn=lambda ids: tok_p4.decode(ids, skip_special_tokens=True),
                        eos_ids=eos_l,
                        pad_id=pad_id,
                        device=device,
                        max_new_tokens=320,
                        bs=125,
                    )
                ck_store[str(ck_tok)] = {
                    "tokens": ck_tok,
                    "acc_pct": ev["acc_pct"],
                    "mean_loss": round(mean_loss, 4),
                    "elapsed_min": round(elapsed_min, 2),
                    "hits": ev["hits"],
                }
                print(f"    [CPT-Scale s{seed} {arm_name} @ {ck_tok/1e6:.1f}M] acc={ev['acc_pct']:.1f}% ({elapsed_min:.1f}m)", flush=True)
                _save(results)
                mod.train()
                if hasattr(mod, "gradient_checkpointing_enable"):
                    mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            _ev_p4(0, 0.0, 0.0)
            run_chunked_cpt_loop(
                mod=mod,
                stream=stream,
                token_checkpoints=[500_000, 1_000_000, 2_000_000],
                eval_cb=_ev_p4,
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

        s_store["paired_mcnemar_rot_vs_nat"] = {
            str(c): _paired_mcnemar_exact(
                s_store["rotated"]["checkpoints"][str(c)]["hits"],
                s_store["natural"]["checkpoints"][str(c)]["hits"],
            )
            for c in ckpts
        }
        s_store["_done"] = True
        _save(results)

    block["_done"] = True
    _save(results)


def run_llama1b_100m_strict_donor(
    results: Dict,
    p_gsm: List[str],
    g_gsm: List[str],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Part D: 100M-token strict-donor CPT scar check on Llama-3.2-1B-Instruct -> Qwen2.5Tok."""
    block = results.setdefault("llama1b_100m_strict_donor", {})
    if block.get("_done"):
        print("[SKIP] llama1b_100m_strict_donor already done.", flush=True)
        return

    print("\n" + "=" * 78, flush=True)
    print("[EXP] Llama-3.2-1B-Instruct -> Qwen2.5Tok Strict-Donor CPT (0 -> 100M tokens)", flush=True)
    print("=" * 78, flush=True)

    mp_1b = resolve_model_id("meta-llama/Llama-3.2-1B-Instruct")
    tok_1b = AutoTokenizer.from_pretrained(mp_1b, local_files_only=LOCAL_FILES_ONLY)
    tok_q25 = AutoTokenizer.from_pretrained(resolve_model_id("Qwen/Qwen2.5-7B-Instruct"), local_files_only=LOCAL_FILES_ONLY)

    mod = AutoModelForCausalLM.from_pretrained(mp_1b, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok_1b))
    eos_l = _get_all_base_eos_ids(mod, tok_1b, Vb)
    eos_set = set(eos_l)
    pad_id = tok_1b.pad_token_id if isinstance(tok_1b.pad_token_id, int) else eos_l[0]

    # Evaluate native baseline first
    enc_native = [tok_1b.encode(p, add_special_tokens=True) for p in p_gsm]
    mod.eval()
    with torch.no_grad():
        ev_nat = eval_gsm8k_detailed(
            mod=mod, enc_prompts=enc_native, raw_prompts=p_gsm, golds=g_gsm,
            decode_fn=lambda ids: tok_1b.decode(ids, skip_special_tokens=True),
            eos_ids=eos_l, pad_id=pad_id, device=device, max_new_tokens=320, bs=125,
        )
    block["native_gsm8k_acc_pct"] = ev_nat["acc_pct"]
    print(f"  [EXP] Native Llama-3.2-1B GSM8K: {ev_nat['acc_pct']}%", flush=True)

    # Mask multi-digit tokens in both CPT stream and decoding to isolate pure boundary adaptation cleanly.
    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok_1b, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    num_set = set(num_ids)
    sd_map = {d: tok_1b.encode(str(d), add_special_tokens=False)[0] for d in range(10)}

    def encode_single_digit(txt: str) -> List[int]:
        ids = tok_1b.encode(txt, add_special_tokens=False)
        out = []
        for t in ids:
            if t in num_set:
                s = decode_piece_surface_fixed(tok_1b, t)
                out.extend(sd_map[int(ch)] for ch in s)
            else:
                out.append(t)
        return out

    # Build 100M token single-digit stream (2 passes over ~55M unique tokens -> 100M tokens!)
    all_docs = []
    with CORPUS_55M.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("text"):
                all_docs.append(d["text"])
    eos_id = int(tok_1b.eos_token_id) if tok_1b.eos_token_id is not None else 0
    need_100m = 100_008_192
    uniq = []
    for txt in all_docs:
        uniq.extend(encode_single_digit(txt))
        uniq.append(eos_id)
        if len(uniq) >= need_100m:
            break
    stream = list(uniq)
    while len(stream) < need_100m:
        stream.extend(uniq)
    stream = stream[:need_100m]
    block["stream_unique_tokens"] = len(uniq)
    block["stream_epochs"] = round(100_000_000 / max(1, len(uniq)), 3)
    print(f"  [EXP] Built 100M single-digit stream (unique={len(uniq):,}, epochs={block['stream_epochs']})", flush=True)

    # Zero-out/ban multi-digit output logits permanently during eval by setting ban_mask in eval
    ban_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    enc_split = [[tok_1b.bos_token_id] + encode_single_digit(p) if tok_1b.bos_token_id is not None else encode_single_digit(p) for p in p_gsm]
    probes = make_digit_copy_and_ood_probes(seed=2027)

    # Untie lm_head so both E_in and W_U adapt freely
    if getattr(mod.config, "tie_word_embeddings", False) or (
        mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr()
    ):
        mod.lm_head.weight = torch.nn.Parameter(mod.get_input_embeddings().weight.detach().clone())
        mod.config.tie_word_embeddings = False

    ck_store = block.setdefault("checkpoints", {})

    def _ev_1b(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
        mod.eval()
        if hasattr(mod, "gradient_checkpointing_disable"):
            mod.gradient_checkpointing_disable()
        with torch.no_grad():
            # Masked batched greedy decode banning multi-digit output tokens.
            hits, over_exts, truncs = [], 0, 0
            for s0 in range(0, len(enc_split), 125):
                ch = enc_split[s0 : s0 + 125]
                gch = g_gsm[s0 : s0 + 125]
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
                lg.index_fill_(1, ban_t, -1e9)
                nxt = lg.argmax(dim=-1)
                gens = [[] for _ in range(B)]
                done = [False] * B
                for bi in range(B):
                    t = int(nxt[bi].item())
                    if t in eos_set:
                        done[bi] = True
                    else:
                        gens[bi].append(t)
                cm = msk
                for _ in range(319):
                    if all(done):
                        break
                    cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    out = mod(input_ids=nxt.unsqueeze(1), attention_mask=cm, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    lg = out.logits[:, -1, :]
                    lg.index_fill_(1, ban_t, -1e9)
                    nxt = lg.argmax(dim=-1)
                    for bi in range(B):
                        if not done[bi]:
                            t = int(nxt[bi].item())
                            if t in eos_set:
                                done[bi] = True
                            else:
                                gens[bi].append(t)
                for bi, gids in enumerate(gens):
                    txt = tok_1b.decode(gids, skip_special_tokens=True)
                    pr = extract_pred_num(txt)
                    ok = 1 if (pr and norm_num(pr) == gch[bi]) else 0
                    hits.append(ok)
                    if not ok and pr is not None and gch[bi] is not None:
                        if len(str(norm_num(pr))) > len(str(gch[bi])):
                            over_exts += 1
                        elif len(str(norm_num(pr))) < len(str(gch[bi])):
                            truncs += 1

            # Evaluate 3-digit copy & OOD probes
            probe_out = {}
            for pname in ["copy_3d", "ood_4d", "ood_dec", "ood_neg"]:
                p_seqs = [[tok_1b.bos_token_id] + encode_single_digit(pr) if tok_1b.bos_token_id is not None else encode_single_digit(pr) for pr, _ in probes[pname]]
                p_golds = [int(gd) for _, gd in probes[pname]]
                # Mask multi-digit logits by passing modified eval? In single-step probe, digits are unmasked; check if model predicts multi-digit
                pr_ev = eval_single_step_digit_probe(mod, p_seqs, p_golds, sd_map, pad_id, device)
                probe_out[pname] = {
                    "greedy_pct": pr_ev["greedy_exact_pct"],
                    "cond_pct": pr_ev["cond_rank_pct"],
                    "p_digit_pct": pr_ev["p_digit_mean_pct"],
                }

        ck_store[str(ck_tok)] = {
            "tokens": ck_tok,
            "gsm8k_acc_pct": round(float(np.mean(hits) * 100.0), 2),
            "over_ext_pct": round(100.0 * over_exts / len(hits), 2),
            "trunc_pct": round(100.0 * truncs / len(hits), 2),
            "probes": probe_out,
            "mean_loss": round(mean_loss, 4),
            "elapsed_min": round(elapsed_min, 2),
            "hits": hits,
        }
        print(
            f"    [CPT-Scale 1B @ {ck_tok/1e6:5.1f}M] GSM8K={ck_store[str(ck_tok)]['gsm8k_acc_pct']:5.1f}% "
            f"(Native {block['native_gsm8k_acc_pct']}%) | over_ext={ck_store[str(ck_tok)]['over_ext_pct']:.1f}% | "
            f"3d={probe_out['copy_3d']['greedy_pct']:.1f}% | 4d={probe_out['ood_4d']['greedy_pct']:.1f}% | "
            f"dec={probe_out['ood_dec']['greedy_pct']:.1f}% | neg={probe_out['ood_neg']['greedy_pct']:.1f}% ({elapsed_min:.1f}m)",
            flush=True,
        )
        _save(results)
        mod.train()
        if hasattr(mod, "gradient_checkpointing_enable"):
            mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    _ev_1b(0, 0.0, 0.0)
    run_chunked_cpt_loop(
        mod=mod,
        stream=stream,
        token_checkpoints=[2_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000, 100_000_000],
        eval_cb=_ev_1b,
        device=device,
        lr=2e-5,
        seq_len=1024,
        micro_bs=16,
        grad_accum=4,
        train_mode="full",
    )
    block["_done"] = True
    _save(results)
    del mod
    clear_mem()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["multiseed", "web_vs_math", "phi4_multiseed", "llama1b_100m"],
        choices=["multiseed", "web_vs_math", "phi4_multiseed", "llama1b_100m"],
    )
    args = parser.parse_args()
    parts = {p.lower() for p in args.parts}

    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "industrial_cpt_scaling"

    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    if "multiseed" in parts or "web_vs_math" in parts:
        mp_l32 = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
        tok_l32 = AutoTokenizer.from_pretrained(mp_l32, local_files_only=LOCAL_FILES_ONLY)
        mod0 = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=dtype, local_files_only=LOCAL_FILES_ONLY)
        E_base_l32 = mod0.get_input_embeddings().weight.detach().float().cpu().clone()
        Vb = E_base_l32.shape[0]
        Vlim = min(Vb, len(tok_l32))
        del mod0
        clear_mem()

        num_ids = sorted(
            tid for tid in range(Vlim)
            if (s := decode_piece_surface_fixed(tok_l32, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        )
        sd_ids = [tok_l32.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        U_digit = _build_orthonormal_basis_from_rows(E_base_l32[sd_ids])

        print("[EXP] Building OLMo-2 -> Llama-3.2-3B zero-oracle OMP-16 numeric rows...", flush=True)
        M_raw, omp_audit = build_olmo2_to_llama32_omp16_num_rows(tok_l32, E_base_l32, num_ids, device)
        M_proj = zero_oracle_proj_out_U(M_raw, U_digit)
        results["llama32_omp16_audit"] = {
            **omp_audit,
            "E_dig_raw": round(energy_in_subspace_raw(M_raw, U_digit), 5),
            "E_dig_proj": round(energy_in_subspace_raw(M_proj, U_digit), 5),
            "cos_raw": round(float(F.cosine_similarity(M_raw, E_base_l32[num_ids], dim=-1).mean().item()), 4),
            "cos_proj": round(float(F.cosine_similarity(M_proj, E_base_l32[num_ids], dim=-1).mean().item()), 4),
        }
        _save(results)

        # Part A: 3-seed replication (seeds 2028 & 2029, 0 -> 5M mixed stream)
        if "multiseed" in parts:
            blk_a = results.setdefault("multiseed_5m_omp", {})
            for seed in [2028, 2029]:
                s_dict = blk_a.setdefault(f"seed_{seed}", {})
                if s_dict.get("_done"):
                    print(f"[SKIP] multiseed seed_{seed} already done.", flush=True)
                    continue
                s_info = build_shuffled_cpt_stream(tok_l32, target_tokens=5_000_000, seed=seed, mix_mode="mixed")
                run_llama32_omp_cpt_pair(
                    mp_l32, tok_l32, num_ids, U_digit, M_raw, M_proj, p_gsm, g_gsm,
                    s_info, [0, 1_000_000, 2_000_000, 5_000_000], device, dtype,
                    f"multiseed_s{seed}", s_dict, lambda: _save(results),
                )
            blk_a["_done"] = True
            _save(results)

        # Part B: Per-Token Update Scaling (Math-Heavy 25M vs 95%-Web 25M)
        if "web_vs_math" in parts:
            blk_b = results.setdefault("web_vs_math_25m_scaling", {})
            for mix_key, mix_mode, ckpts in [
                ("industrial_web95_25m", "industrial_web", [0, 2_000_000, 5_000_000, 10_000_000, 25_000_000]),
                ("math_heavy_25m", "mixed", [0, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 25_000_000]),
            ]:
                m_dict = blk_b.setdefault(mix_key, {})
                if m_dict.get("_done"):
                    print(f"[SKIP] web_vs_math {mix_key} already done.", flush=True)
                    continue
                s_info = build_shuffled_cpt_stream(tok_l32, target_tokens=max(ckpts), seed=2027, mix_mode=mix_mode)
                run_llama32_omp_cpt_pair(
                    mp_l32, tok_l32, num_ids, U_digit, M_raw, M_proj, p_gsm, g_gsm,
                    s_info, ckpts, device, dtype,
                    f"scaling_{mix_key}", m_dict, lambda: _save(results),
                )
            blk_b["_done"] = True
            _save(results)

    if "phi4_multiseed" in parts:
        run_phi4_multiseed_warmstart(results, p_gsm, g_gsm, device, dtype)

    if "llama1b_100m" in parts:
        run_llama1b_100m_strict_donor(results, p_gsm, g_gsm, device, dtype)

    print("\n[EXP] ALL REQUESTED PARTS DONE!", flush=True)


if __name__ == "__main__":
    main()
