#!/usr/bin/env python3
"""
FP32 Master-Weight CPT Precision Control & Full-Test/MBPP Hygiene Audits
========================================================================
Three targeted, high-precision controls addressing residual mechanistic and
audit questions:

  Part A (FP32 Master-Weight CPT Precision Control, Llama-3.2-3B-Instruct,
          5M tokens, held-out seed=2028, GSM8K [0:250]):
    Decouples bfloat16 optimizer rounding starvation from intrinsic geometric
    persistence by training with full float32 master weights + float32 fused
    AdamW moment buffers under bfloat16 autocast forward/backward:
      - bf16_std_1x_raw_1m_audit : pure bfloat16 reference at 1M measuring
                                   exact nonzero element-write fraction
      - fp32_std_1x_raw          : Standard stream, 1x LR (2e-5), Raw OMP-16
      - fp32_enriched_1x_raw     : 12.7x Inventory-Enriched stream, 1x LR, Raw
      - fp32_std_1x_proj         : Standard stream, 1x LR (2e-5), ProjDigit

  Part B (100% Test-Text-Independent Full GSM8K n=1,319 + Termination Taxonomy,
          Llama-3.1-8B-Instruct, bs=125, max_new_tokens=320):
    Constructs OLMo-2 -> Llama-3.1 OMP-16 excluding ONLY multi-digit targets
    and single digits (zero use of any test-derived word list), evaluates all
    1,319 items across Native / Output Split / OMP-16 Raw / ProjDigit, saves
    full per-item hits (enabling exact [0:250], [250:1319], and excl-[250:550]
    n=1,019 audits), and logs EOS vs. max-token vs. truncated termination rates.

  Part C (MBPP-257 Exact Termination Taxonomy, Qwen2.5-Coder-7B-Instruct,
          max_new_tokens=256, bs=43):
    Logs exact Pass@1, EOS termination rate, max-token termination rate, and
    generation lengths for Native vs. Output Split (DeepSeek-Coder mask).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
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

from core.eval_harness import extract_pred_num, norm_num
from core.model_registry import resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319
from core.tokenizer_utils import _get_single_digit_map, _token_str_map_fixed
from cpt_bridge import eval_gsm8k_detailed
from omp_and_hotpot_retention import (
    OUT_DIR,
    _paired_mcnemar_exact,
    clear_mem,
    compute_iterative_omp_matrix,
)
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    zero_oracle_proj_out_U,
)
from fulltest_verification import _slice_bias_check
from industrial_cpt_scaling import (
    build_olmo2_to_llama32_omp16_num_rows,
    build_shuffled_cpt_stream,
    compute_exact_token_update_stats,
)
from extra_families_mbpp_and_latency import extract_python_code, run_python_unit_test
from frequency_controlled_exposure import build_high_exposure_neutral_stream
from higher_embed_lr_ablation import (
    BASE_LR,
    EFF_BS_TOKENS,
    GRAD_ACCUM,
    MICRO_BS,
    SEQ_LEN,
    _build_param_groups,
    _untie_embeddings_if_needed,
)

OUT_JSON = OUT_DIR / "fp32_master_cpt_and_hygiene_results.json"
CKPTS_5M = [0, 1_000_000, 2_000_000, 5_000_000]
LOCAL_FILES_ONLY = True


def _load() -> Dict:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {}


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def _paired_bootstrap_ci(hits_a: Sequence[int], hits_b: Sequence[int], n_boot: int = 10000, seed: int = 2027) -> Dict:
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
    }


def _compute_precision_displacement(
    mod,
    num_tid_t: torch.Tensor,
    shared_tid_t: torch.Tensor,
    E_in_num_0_cpu: torch.Tensor,
    W_U_num_0_cpu: torch.Tensor,
    E_ex_num_cpu: torch.Tensor,
    E_in_sh_0_cpu: torch.Tensor,
    U_digit: torch.Tensor,
) -> Dict[str, float]:
    with torch.no_grad():
        E_live = mod.get_input_embeddings().weight
        W_live = mod.get_output_embeddings().weight

        cur_ein_num = E_live[num_tid_t].detach().float().cpu()
        cur_wu_num = W_live[num_tid_t].detach().float().cpu()
        ein_num_diff = (cur_ein_num - E_in_num_0_cpu).norm(dim=-1)
        ein_num_rel = ein_num_diff / E_in_num_0_cpu.norm(dim=-1).clamp_min(1e-8)
        wu_num_diff = (cur_wu_num - W_U_num_0_cpu).norm(dim=-1)
        wu_num_rel = wu_num_diff / W_U_num_0_cpu.norm(dim=-1).clamp_min(1e-8)

        # Exact element-wise and row-wise nonzero write fractions
        nz_elem_num = float((cur_ein_num != E_in_num_0_cpu).float().mean().item() * 100.0)
        nz_row_num = float(((cur_ein_num != E_in_num_0_cpu).any(dim=-1)).float().mean().item() * 100.0)

        cur_ein_sh = E_live[shared_tid_t].detach().float().cpu()
        ein_sh_diff = (cur_ein_sh - E_in_sh_0_cpu).norm(dim=-1)
        ein_sh_rel = ein_sh_diff / E_in_sh_0_cpu.norm(dim=-1).clamp_min(1e-8)
        nz_elem_sh = float((cur_ein_sh != E_in_sh_0_cpu).float().mean().item() * 100.0)
        cos_init_sh = float(F.cosine_similarity(cur_ein_sh, E_in_sh_0_cpu, dim=-1).mean().item())

        e_dig = energy_in_subspace_raw(cur_ein_num, U_digit)
        cos_ex_num = float(F.cosine_similarity(cur_ein_num, E_ex_num_cpu, dim=-1).mean().item())
        cos_init_num = float(F.cosine_similarity(cur_ein_num, E_in_num_0_cpu, dim=-1).mean().item())

    return {
        "E_dig": round(e_dig, 5),
        "cos_to_exact_num": round(cos_ex_num, 5),
        "cos_to_init_num": round(cos_init_num, 5),
        "med_ein_num_l2_disp": round(float(ein_num_diff.median().item()), 6),
        "med_ein_num_rel_disp": round(float(ein_num_rel.median().item()), 6),
        "med_wu_num_rel_disp": round(float(wu_num_rel.median().item()), 6),
        "med_ein_shared_rel_disp": round(float(ein_sh_rel.median().item()), 6),
        "cos_to_init_shared": round(cos_init_sh, 6),
        "nonzero_elem_write_num_pct": round(nz_elem_num, 2),
        "nonzero_row_write_num_pct": round(nz_row_num, 2),
        "nonzero_elem_write_shared_pct": round(nz_elem_sh, 2),
    }


def run_precision_cpt_loop(
    mod,
    stream: List[int],
    token_checkpoints: List[int],
    eval_cb: Callable[[int, float, float], None],
    device: torch.device,
    use_fp32_master: bool,
    base_lr: float = BASE_LR,
    embed_lr_mult: float = 1.0,
    seq_len: int = SEQ_LEN,
    micro_bs: int = MICRO_BS,
    grad_accum: int = GRAD_ACCUM,
    warmup_frac: float = 0.05,
    total_stream_tokens_for_schedule: Optional[int] = None,
) -> Dict:
    param_groups, trainable, pg_audit = _build_param_groups(
        mod=mod, base_lr=base_lr, embed_lr_mult=embed_lr_mult, train_mode="full"
    )
    embed_w = mod.get_input_embeddings().weight

    if hasattr(mod, "gradient_checkpointing_enable"):
        mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=0.01, fused=(device.type == "cuda"))

    n_seqs = (len(stream) - 1) // seq_len
    sched_seqs = (total_stream_tokens_for_schedule - 1) // seq_len if total_stream_tokens_for_schedule else n_seqs
    total_opt_steps = max(1, math.ceil(sched_seqs / (micro_bs * grad_accum)))
    warmup_steps = max(1, int(warmup_frac * total_opt_steps))
    sorted_ckpts = sorted(token_checkpoints)
    next_idx = 0
    seen_toks = 0
    step = 0

    def _set_lr(cur_step: int) -> float:
        if cur_step < warmup_steps:
            cur_base = base_lr * float(cur_step + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            cur_base = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_base * pg["lr_mult"]
        return cur_base

    mod.train()
    opt.zero_grad(set_to_none=True)
    running_loss = 0.0
    window_loss = 0.0
    window_micro = 0
    n_micro = 0
    t0 = time.time()
    dtype_audit: Dict[str, str] = {}

    for s0 in range(0, n_seqs, micro_bs):
        if sorted_ckpts and next_idx >= len(sorted_ckpts):
            break
        batch = [stream[bi * seq_len : (bi + 1) * seq_len + 1] for bi in range(s0, min(s0 + micro_bs, n_seqs))]
        if not batch:
            break
        t_batch = torch.tensor(batch, dtype=torch.long, device=device)
        inp, tgt = t_batch[:, :-1], t_batch[:, 1:]

        if use_fp32_master:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = mod.model(input_ids=inp, use_cache=False).last_hidden_state
            flat_h = h.reshape(-1, h.shape[-1])
            h_leaf = flat_h.detach().requires_grad_(True)
            flat_t = tgt.reshape(-1)
            n_toks = flat_t.numel()
            chunk_sz = 1024
            loss_sum = 0.0
            for c0 in range(0, n_toks, chunk_sz):
                c1 = min(n_toks, c0 + chunk_sz)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c_logits = mod.lm_head(h_leaf[c0:c1]).float()
                c_loss = F.cross_entropy(c_logits, flat_t[c0:c1], reduction="sum") / (n_toks * grad_accum)
                c_loss.backward()
                loss_sum += float(c_loss.item()) * grad_accum
            flat_h.backward(h_leaf.grad)
        else:
            h = mod.model(input_ids=inp, use_cache=False).last_hidden_state
            flat_h = h.reshape(-1, h.shape[-1])
            h_leaf = flat_h.detach().requires_grad_(True)
            flat_t = tgt.reshape(-1)
            n_toks = flat_t.numel()
            chunk_sz = 1024
            loss_sum = 0.0
            for c0 in range(0, n_toks, chunk_sz):
                c1 = min(n_toks, c0 + chunk_sz)
                c_logits = mod.lm_head(h_leaf[c0:c1]).float()
                c_loss = F.cross_entropy(c_logits, flat_t[c0:c1], reduction="sum") / (n_toks * grad_accum)
                c_loss.backward()
                loss_sum += float(c_loss.item()) * grad_accum
            flat_h.backward(h_leaf.grad)

        running_loss += loss_sum
        window_loss += loss_sum
        window_micro += 1
        n_micro += 1
        seen_toks += inp.numel()

        hit_ckpt = (next_idx < len(sorted_ckpts)) and (seen_toks >= sorted_ckpts[next_idx])
        if n_micro % grad_accum == 0 or hit_ckpt:
            _set_lr(step)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            if step == 0:
                st = opt.state[embed_w]
                dtype_audit = {
                    "param_dtype": str(embed_w.dtype),
                    "grad_dtype": str(embed_w.grad.dtype) if embed_w.grad is not None else "None",
                    "exp_avg_dtype": str(st["exp_avg"].dtype),
                    "exp_avg_sq_dtype": str(st["exp_avg_sq"].dtype),
                }
                expected = torch.float32 if use_fp32_master else torch.bfloat16
                assert embed_w.dtype == expected, f"Expected {expected}, got {embed_w.dtype}"
                assert st["exp_avg"].dtype == expected, f"Expected exp_avg {expected}, got {st['exp_avg'].dtype}"
                assert st["exp_avg_sq"].dtype == expected, f"Expected exp_avg_sq {expected}, got {st['exp_avg_sq'].dtype}"
                print(f"    [Precision Audit VERIFIED] {dtype_audit}", flush=True)
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                dt = max(1e-3, time.time() - t0)
                print(
                    f"    [step {step:3d}/{total_opt_steps} | cum={seen_toks/1e6:5.2f}M | "
                    f"lr={opt.param_groups[0]['lr']:.2e} | loss={window_loss/max(1,window_micro):.4f} | "
                    f"{seen_toks/dt:,.0f} tok/s]",
                    flush=True,
                )
                window_loss = 0.0
                window_micro = 0

        if hit_ckpt:
            ckpt_tok = sorted_ckpts[next_idx]
            mean_l = round(running_loss / max(1, n_micro), 4)
            elapsed_m = round((time.time() - t0) / 60.0, 2)
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            eval_cb(ckpt_tok, mean_l, elapsed_m)
            next_idx += 1
            if next_idx >= len(sorted_ckpts):
                break
            mod.train()
            if hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    del opt
    clear_mem()
    return {
        "dtype_audit": dtype_audit,
        "opt_steps_run": step,
        "tokens_consumed": seen_toks,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def run_part_a_fp32_master_cpt(results: Dict, gsm_all: List[Dict], device: torch.device) -> None:
    part_a = results.setdefault("part_30a_fp32_master_cpt", {})
    arms_store = part_a.setdefault("arms", {})

    print("=" * 82, flush=True)
    print("EXP Z30 PART A: FP32 Master-Weight CPT Precision Control (Llama-3.2-3B, seed=2028)", flush=True)
    print("=" * 82, flush=True)

    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    mp_l32 = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
    tok_l32 = AutoTokenizer.from_pretrained(mp_l32, local_files_only=LOCAL_FILES_ONLY)
    mod0 = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_base_l32 = mod0.get_input_embeddings().weight.detach().float().cpu().clone()
    Vb = E_base_l32.shape[0]
    Vlim = min(Vb, len(tok_l32))
    eos_l = _get_all_base_eos_ids(mod0, tok_l32, Vb)
    pad_id = tok_l32.pad_token_id if isinstance(tok_l32.pad_token_id, int) else eos_l[0]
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

    excl = set(num_ids) | set(sd_ids) | set(tok_l32.all_special_ids)
    cand_shared = [
        tid
        for tid in range(Vlim)
        if tid not in excl and (s := decode_piece_surface_fixed(tok_l32, tid)) and "\ufffd" not in s
    ]
    shared_ids = sorted(random.Random(2028).sample(cand_shared, 4096))

    # Build exact Z28 standard stream & exact Z27 12.7x enriched stream (seed=2028)
    std_info = build_shuffled_cpt_stream(tok_l32, target_tokens=5_000_000, seed=2028, mix_mode="mixed")
    std_stream = std_info["tokens"]
    enr_info, enr_audit = build_high_exposure_neutral_stream(
        tok_l32, std_stream, num_ids, target_tokens=5_000_000, seed=2028
    )
    enr_stream = enr_info["tokens"]

    upd_std = compute_exact_token_update_stats(std_stream, num_ids, 5_000_000, EFF_BS_TOKENS)
    upd_enr = compute_exact_token_update_stats(enr_stream, num_ids, 5_000_000, EFF_BS_TOKENS)
    print(
        f"  [Streams] Std 5M med_steps={upd_std['median_opt_steps']} | "
        f"Enriched 5M med_steps={upd_enr['median_opt_steps']} (ratio={upd_enr['median_opt_steps']/max(1,upd_std['median_opt_steps']):.1f}x)",
        flush=True,
    )

    M_raw, omp_audit = build_olmo2_to_llama32_omp16_num_rows(tok_l32, E_base_l32, num_ids, device)
    M_proj = zero_oracle_proj_out_U(M_raw, U_digit)
    # Match exact bfloat16 step-0 quantization before casting to fp32 master weights
    M_raw_init = M_raw.to(torch.bfloat16).float()
    M_proj_init = M_proj.to(torch.bfloat16).float()

    part_a.update({
        "model": "meta-llama/Llama-3.2-3B-Instruct",
        "seed": 2028,
        "base_lr": BASE_LR,
        "eff_bs_tokens": EFF_BS_TOKENS,
        "std_5m_med_steps": upd_std["median_opt_steps"],
        "enriched_5m_med_steps": upd_enr["median_opt_steps"],
        "init_E_dig_raw": round(energy_in_subspace_raw(M_raw_init, U_digit), 5),
        "init_E_dig_proj": round(energy_in_subspace_raw(M_proj_init, U_digit), 5),
    })

    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    shared_tid_t = torch.tensor(shared_ids, dtype=torch.long, device=device)
    enc_prompts = [tok_l32.encode(p, add_special_tokens=True) for p in p_gsm]

    arm_specs = [
        ("bf16_std_1x_raw_1m_audit", False, std_stream, M_raw_init, [0, 1_000_000], len(std_stream)),
        ("fp32_std_1x_raw", True, std_stream, M_raw_init, CKPTS_5M, len(std_stream)),
        ("fp32_enriched_1x_raw", True, enr_stream, M_raw_init, CKPTS_5M, len(enr_stream)),
        ("fp32_std_1x_proj", True, std_stream, M_proj_init, CKPTS_5M, len(std_stream)),
    ]

    for arm_name, use_fp32, cur_stream, M_init, ckpts, sched_len in arm_specs:
        if arm_name in arms_store and arms_store[arm_name].get("_done"):
            print(f"\n[Z30A {arm_name}] Skipping (already done)", flush=True)
            continue

        print(f"\n{'='*78}\n[Z30A] Starting arm: {arm_name} (fp32_master={use_fp32}, ckpts={ckpts})\n{'='*78}", flush=True)
        load_dtype = torch.float32 if use_fp32 else torch.bfloat16
        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=load_dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        _untie_embeddings_if_needed(mod)
        with torch.no_grad():
            mod.get_input_embeddings().weight[num_tid_t] = M_init.to(device=device, dtype=load_dtype)

        E_in_num_0 = mod.get_input_embeddings().weight[num_tid_t].detach().float().cpu().clone()
        W_U_num_0 = mod.get_output_embeddings().weight[num_tid_t].detach().float().cpu().clone()
        E_in_sh_0 = mod.get_input_embeddings().weight[shared_tid_t].detach().float().cpu().clone()

        ck_results: Dict[str, Dict] = {}

        def _eval_at(tok_k: int, mean_l: float, el_m: float) -> None:
            with torch.no_grad():
                if use_fp32:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ev = eval_gsm8k_detailed(
                            mod, enc_prompts, p_gsm, g_gsm,
                            lambda ids: tok_l32.decode(ids, skip_special_tokens=True),
                            eos_l, pad_id, device, max_new_tokens=384, bs=125,
                        )
                else:
                    ev = eval_gsm8k_detailed(
                        mod, enc_prompts, p_gsm, g_gsm,
                        lambda ids: tok_l32.decode(ids, skip_special_tokens=True),
                        eos_l, pad_id, device, max_new_tokens=384, bs=125,
                    )
            geom = _compute_precision_displacement(
                mod, num_tid_t, shared_tid_t, E_in_num_0, W_U_num_0, E_ex_num, E_in_sh_0, U_digit
            )
            entry = {
                "tokens": tok_k,
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev["strict_hash_pct"],
                "trunc_pct": ev.get("trunc_pct", 0.0),
                "over_ext_pct": ev.get("over_ext_pct", ev.get("ov5_pct", 0.0)),
                "mean_loss": mean_l,
                "elapsed_min": el_m,
                **geom,
                "hits": ev["hits"],
            }
            ck_results[str(tok_k)] = entry
            print(
                f"    [Z30A {arm_name} @ {tok_k/1e6:3.1f}M] acc={ev['acc_pct']:5.1f}% (strict {ev['strict_hash_pct']:4.1f}%) | "
                f"E_dig={geom['E_dig']:.5f} | dEin_num={geom['med_ein_num_rel_disp']*100:5.2f}% | "
                f"dWU_num={geom['med_wu_num_rel_disp']*100:5.2f}% | nzElemNum={geom['nonzero_elem_write_num_pct']:6.2f}% | "
                f"nzElemSh={geom['nonzero_elem_write_shared_pct']:6.2f}% | {el_m:.1f}m",
                flush=True,
            )

        mod.eval()
        _eval_at(0, 0.0, 0.0)
        run_meta = run_precision_cpt_loop(
            mod=mod,
            stream=cur_stream,
            token_checkpoints=[c for c in ckpts if c > 0],
            eval_cb=_eval_at,
            device=device,
            use_fp32_master=use_fp32,
            base_lr=BASE_LR,
            embed_lr_mult=1.0,
            total_stream_tokens_for_schedule=sched_len,
        )
        arms_store[arm_name] = {
            "use_fp32_master": use_fp32,
            "run_meta": run_meta,
            "checkpoints": ck_results,
            "_done": True,
        }
        _save(results)
        del mod
        clear_mem()

    # Paired contrasts at 5M across FP32 arms
    if all(a in arms_store and "5000000" in arms_store[a]["checkpoints"] for a in ["fp32_std_1x_raw", "fp32_enriched_1x_raw", "fp32_std_1x_proj"]):
        h_std_raw = arms_store["fp32_std_1x_raw"]["checkpoints"]["5000000"]["hits"]
        h_enr_raw = arms_store["fp32_enriched_1x_raw"]["checkpoints"]["5000000"]["hits"]
        h_std_proj = arms_store["fp32_std_1x_proj"]["checkpoints"]["5000000"]["hits"]
        part_a["paired_contrasts_5m"] = {
            "fp32_proj_vs_std_raw": {
                **_paired_mcnemar_exact(h_std_proj, h_std_raw),
                **_paired_bootstrap_ci(h_std_proj, h_std_raw),
            },
            "fp32_enriched_vs_std_raw": {
                **_paired_mcnemar_exact(h_enr_raw, h_std_raw),
                **_paired_bootstrap_ci(h_enr_raw, h_std_raw),
            },
        }
        part_a["_done"] = True
        _save(results)
        print("\n[Z30A 5M CONTRASTS]", json.dumps(part_a["paired_contrasts_5m"], indent=2), flush=True)


@torch.no_grad()
def _generate_gsm8k_with_termination(
    mod,
    enc_list: List[List[int]],
    golds: List[str],
    decode_fn: Callable[[List[int]], str],
    eos_ids: Sequence[int],
    pad_id: int,
    device: torch.device,
    ban_t: Optional[torch.Tensor] = None,
    max_new_tokens: int = 320,
    bs: int = 125,
) -> Dict:
    eos_set = set(eos_ids)
    all_g: List[List[int]] = []
    eos_flags: List[int] = []
    max_tok_flags: List[int] = []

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
        del past
        for bi in range(B):
            hit_eos = 1 if (gs[bi] and gs[bi][-1] in eos_set) else 0
            hit_max = 1 if (not hit_eos and len(gs[bi]) >= max_new_tokens) else 0
            eos_flags.append(hit_eos)
            max_tok_flags.append(hit_max)
            all_g.append(gs[bi])

    hits: List[int] = []
    strict_hits: List[int] = []
    mid_trunc_flags: List[int] = []
    gen_lens = [len(g) for g in all_g]

    for g_ids, gold, is_eos in zip(all_g, golds, eos_flags):
        txt = decode_fn(g_ids)
        pred_any = norm_num(extract_pred_num(txt))
        hits.append(1 if pred_any == gold else 0)
        m_hash = re.findall(r"####\s*(-?\d[\d,\.]*)", txt)
        p_strict = norm_num(m_hash[-1]) if m_hash else ""
        strict_hits.append(1 if p_strict == gold else 0)
        # Early / mid-number truncation: ended via EOS without emitting a valid #### answer
        no_hash = (len(m_hash) == 0)
        mid_trunc_flags.append(1 if (is_eos and no_hash) else 0)

    n = len(hits)
    # Disjoint excl-[250:550] slice: [0:250] union [550:1319] = 1,019 items
    idx_excl = list(range(0, min(250, n))) + list(range(min(550, n), n))
    excl_acc = round(float(np.mean([hits[i] for i in idx_excl]) * 100.0), 2) if idx_excl else 0.0

    return {
        "n": n,
        "acc_pct": round(float(np.mean(hits) * 100.0), 2),
        "strict_hash_pct": round(float(np.mean(strict_hits) * 100.0), 2),
        "eos_term_pct": round(float(np.mean(eos_flags) * 100.0), 2),
        "max_tok_term_pct": round(float(np.mean(max_tok_flags) * 100.0), 2),
        "eos_no_hash_trunc_pct": round(float(np.mean(mid_trunc_flags) * 100.0), 2),
        "mean_gen_tokens": round(float(np.mean(gen_lens)), 1),
        "median_gen_tokens": round(float(np.median(gen_lens)), 1),
        "slice_bias": _slice_bias_check(hits, min(250, n)),
        "excl_250_550_n": len(idx_excl),
        "excl_250_550_acc_pct": excl_acc,
        "hits": hits,
    }


def run_part_b_full_gsm8k_notestlist(results: Dict, gsm_all: List[Dict], device: torch.device) -> None:
    blk = results.setdefault("part_30b_full_gsm8k_notestlist_and_term", {})
    if blk.get("_done"):
        print("\n[Z30B] Skipping (already done)", flush=True)
        return

    t0 = time.time()
    print("\n" + "=" * 82, flush=True)
    print("EXP Z30 PART B: 100% Test-Text-Independent Full GSM8K (n=1,319) + Termination Audit", flush=True)
    print("=" * 82, flush=True)

    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all]

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()

    enc_gsm = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
    dec_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)

    surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
    ban_ids = [tid for tid, s in surf_map.items() if s and s.isascii() and s.isdigit() and len(s) >= 2]
    ban_t = torch.tensor(ban_ids, dtype=torch.long, device=device)

    r_nat = _generate_gsm8k_with_termination(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=125)
    print(
        f"  [Z30B Native      n=1319] Acc={r_nat['acc_pct']:.2f}% | EOS={r_nat['eos_term_pct']:.1f}% | "
        f"MaxTok={r_nat['max_tok_term_pct']:.1f}% | MeanLen={r_nat['mean_gen_tokens']}",
        flush=True,
    )

    r_out = _generate_gsm8k_with_termination(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=ban_t, bs=125)
    print(
        f"  [Z30B OutputSplit n=1319] Acc={r_out['acc_pct']:.2f}% | EOS={r_out['eos_term_pct']:.1f}% | "
        f"MaxTok={r_out['max_tok_term_pct']:.1f}% | EOSNoHash={r_out['eos_no_hash_trunc_pct']:.1f}% | MeanLen={r_out['mean_gen_tokens']}",
        flush=True,
    )

    # 100% test-text-independent OMP-16: exclude ONLY 1,100 numeric targets + 10 single digits
    sd_b = _get_single_digit_map(tok, Vb)
    U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[[sd_b[d] for d in range(10) if d in sd_b]])
    num_ids = [tid for tid, s in surf_map.items() if s and s.isascii() and s.isdigit() and 2 <= len(s) <= 3][:1100]
    excl_only_num = set(num_ids) | set(sd_b.values())

    olmo_p = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
    olmo_tok = AutoTokenizer.from_pretrained(olmo_p, local_files_only=LOCAL_FILES_ONLY)
    olmo_mod = AutoModelForCausalLM.from_pretrained(olmo_p, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_olmo = olmo_mod.get_input_embeddings().weight.detach().float().cpu()
    del olmo_mod
    clear_mem()

    b_map = _token_str_map_fixed(tok, E_base_cpu.shape[0])
    o_map = _token_str_map_fixed(olmo_tok, E_olmo.shape[0])
    sh_strs = [s for s in o_map if s in b_map and b_map[s] not in excl_only_num]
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
        mod.get_input_embeddings().weight[num_t] = M_omp_nm.to(device=device, dtype=torch.bfloat16)
    r_raw = _generate_gsm8k_with_termination(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=125)
    print(
        f"  [Z30B OMP-16 Raw  n=1319] Acc={r_raw['acc_pct']:.2f}% (excl250-550={r_raw['excl_250_550_acc_pct']:.2f}%) | "
        f"EOS={r_raw['eos_term_pct']:.1f}% | MaxTok={r_raw['max_tok_term_pct']:.1f}%",
        flush=True,
    )

    with torch.no_grad():
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
        mod.get_input_embeddings().weight[num_t] = M_omp_proj.to(device=device, dtype=torch.bfloat16)
    r_proj = _generate_gsm8k_with_termination(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=125)
    with torch.no_grad():
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
    print(
        f"  [Z30B ProjDigit   n=1319] Acc={r_proj['acc_pct']:.2f}% (excl250-550={r_proj['excl_250_550_acc_pct']:.2f}%) | "
        f"EOS={r_proj['eos_term_pct']:.1f}% | MaxTok={r_proj['max_tok_term_pct']:.1f}%",
        flush=True,
    )

    mc_full = _paired_mcnemar_exact(r_proj["hits"], r_raw["hits"])
    idx_excl = list(range(0, 250)) + list(range(550, len(gsm_all)))
    mc_excl = _paired_mcnemar_exact([r_proj["hits"][i] for i in idx_excl], [r_raw["hits"][i] for i in idx_excl])
    # Effect heterogeneity [0:250] vs [250:1319] paired bootstrap
    diff_all = np.asarray(r_proj["hits"], dtype=float) - np.asarray(r_raw["hits"], dtype=float)
    rng = np.random.default_rng(2027)
    b1 = diff_all[:250][rng.integers(0, 250, size=(10000, 250))].mean(axis=1) * 100.0
    b2 = diff_all[250:][rng.integers(0, len(diff_all) - 250, size=(10000, len(diff_all) - 250))].mean(axis=1) * 100.0
    het_lo, het_hi = np.percentile(b1 - b2, [2.5, 97.5])

    blk.update({
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "n_items": len(gsm_all),
        "n_anchors_no_test_list": int(len(sh_strs)),
        "omp_audit": aud_omp,
        "native": r_nat,
        "output_split": r_out,
        "omp16_raw_notestlist": r_raw,
        "omp16_projdigit_notestlist": r_proj,
        "mcnemar_proj_vs_raw_full1319": mc_full,
        "mcnemar_proj_vs_raw_excl1019": mc_excl,
        "gain_heterogeneity_250_vs_1069": {
            "gain_prefix250_pp": round(float(diff_all[:250].mean() * 100.0), 2),
            "gain_rest1069_pp": round(float(diff_all[250:].mean() * 100.0), 2),
            "diff_pp": round(float((diff_all[:250].mean() - diff_all[250:].mean()) * 100.0), 2),
            "ci95_lo_pp": round(float(het_lo), 2),
            "ci95_hi_pp": round(float(het_hi), 2),
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    })
    _save(results)
    del mod, tok, E_orig_dev
    clear_mem()


@torch.no_grad()
def run_part_c_mbpp_term_audit(results: Dict, device: torch.device) -> None:
    blk = results.setdefault("part_30c_mbpp_term_audit", {})
    if blk.get("_done"):
        print("\n[Z30C] Skipping (already done)", flush=True)
        return

    t0 = time.time()
    print("\n" + "=" * 82, flush=True)
    print("EXP Z30 PART C: MBPP-257 Termination Taxonomy (Qwen2.5-Coder-7B, max_new=256)", flush=True)
    print("=" * 82, flush=True)

    test_items = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    mp = resolve_model_id("Qwen/Qwen2.5-Coder-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    tok_ds = AutoTokenizer.from_pretrained(resolve_model_id("deepseek-ai/deepseek-coder-1.3b-instruct"), local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_output_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

    ds_surfs = {decode_piece_surface_fixed(tok_ds, tid) for tid in range(len(tok_ds))}
    ds_surfs.discard(None)
    sp_ids = set(tok.all_special_ids)
    masked_ids = {
        tid for tid in range(Vlim)
        if tid not in sp_ids and (s := decode_piece_surface_fixed(tok, tid)) and len(s) >= 2 and s not in ds_surfs
    }
    ban_t = torch.tensor(sorted(masked_ids), dtype=torch.long, device=device)

    prompts = []
    for it in test_items:
        tests_str = "\n".join(it["test_list"][:1])
        msg = (
            f"Write a Python function to solve the following task. Output ONLY valid Python code inside ```python ... ```.\n\n"
            f"Task: {it['prompt']}\nExample test:\n{tests_str}"
        )
        txt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        prompts.append(tok.encode(txt, add_special_tokens=False))

    def _eval_mbpp_term(cur_ban: Optional[torch.Tensor]) -> Dict:
        max_new = 256
        bs = 43
        eos_f, max_f, lens, hits = [], [], [], []
        for s0 in range(0, len(prompts), bs):
            ch = prompts[s0 : s0 + bs]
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
            if cur_ban is not None:
                lg[:, cur_ban] = -1e9
            nxt = lg.argmax(dim=-1)
            del op
            gs = [[] for _ in range(B)]
            done = [False] * B
            for stp in range(max_new):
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
                if all_d or stp == max_new - 1:
                    break
                msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                past = op.past_key_values
                lg = op.logits[:, -1, :].float()
                if cur_ban is not None:
                    lg[:, cur_ban] = -1e9
                nxt = lg.argmax(dim=-1)
                del op
            del past
            for bi in range(B):
                g_ids = gs[bi]
                hit_eos = 1 if (g_ids and g_ids[-1] in eos_set) else 0
                hit_max = 1 if (not hit_eos and len(g_ids) >= max_new) else 0
                eos_f.append(hit_eos)
                max_f.append(hit_max)
                lens.append(len(g_ids))
                out_txt = tok.decode(g_ids, skip_special_tokens=True)
                it = test_items[s0 + bi]
                code = extract_python_code(out_txt, "")
                tcode = "\n".join(it.get("test_imports", [])) + "\n" + "\n".join(it["test_list"]) + "\n"
                st = run_python_unit_test(code, tcode, timeout_sec=3.0)
                hits.append(1 if str(st).upper() == "PASS" else 0)
        return {
            "n": len(hits),
            "pass1_pct": round(float(np.mean(hits) * 100.0), 2),
            "eos_term_pct": round(float(np.mean(eos_f) * 100.0), 2),
            "max_tok_term_pct": round(float(np.mean(max_f) * 100.0), 2),
            "mean_gen_tokens": round(float(np.mean(lens)), 1),
            "median_gen_tokens": round(float(np.median(lens)), 1),
            "hits": hits,
        }

    ev_nat = _eval_mbpp_term(None)
    ev_out = _eval_mbpp_term(ban_t)
    print(
        f"  [Z30C MBPP Native     ] Pass@1={ev_nat['pass1_pct']:.1f}% | EOS={ev_nat['eos_term_pct']:.1f}% | MaxTok={ev_nat['max_tok_term_pct']:.1f}% | MeanLen={ev_nat['mean_gen_tokens']}",
        flush=True,
    )
    print(
        f"  [Z30C MBPP OutputSplit] Pass@1={ev_out['pass1_pct']:.1f}% | EOS={ev_out['eos_term_pct']:.1f}% | MaxTok={ev_out['max_tok_term_pct']:.1f}% | MeanLen={ev_out['mean_gen_tokens']}",
        flush=True,
    )

    blk.update({
        "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "n_masked": len(masked_ids),
        "native": ev_nat,
        "output_split": ev_out,
        "elapsed_sec": round(time.time() - t0, 1),
        "_done": True,
    })
    _save(results)
    del mod, tok
    clear_mem()


def run_part_b2_true_shared_notestlist(results: Dict, gsm_all: List[Dict], device: torch.device) -> None:
    # True real-world test-text-independent OMP-16: exclude ONLY the 1,100 multi-digit targets
    # (retaining shared single digits '0'-'9' in the shared anchor pool, with ZERO [250:550] word list!)
    blk2 = results.setdefault("part_30b2_full_gsm8k_true_shared_notestlist", {})
    if not blk2.get("_done"):
        t2 = time.time()
        print("\n" + "=" * 82, flush=True)
        print("EXP Z30 PART B2: Real-World Shared-Digits Test-Text-Independent Full GSM8K (n=1,319)", flush=True)
        print("=" * 82, flush=True)
        p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all]
        g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all]
        mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
        E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
        enc_gsm = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
        dec_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)
        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
        sd_b = _get_single_digit_map(tok, Vb)
        U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[[sd_b[d] for d in range(10) if d in sd_b]])
        num_ids = [tid for tid, s in surf_map.items() if s and s.isascii() and s.isdigit() and 2 <= len(s) <= 3][:1100]
        excl_multidigit_only = set(num_ids)

        olmo_p = resolve_model_id("allenai/OLMo-2-1124-7B-Instruct")
        olmo_tok = AutoTokenizer.from_pretrained(olmo_p, local_files_only=LOCAL_FILES_ONLY)
        olmo_mod = AutoModelForCausalLM.from_pretrained(olmo_p, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
        E_olmo = olmo_mod.get_input_embeddings().weight.detach().float().cpu()
        del olmo_mod
        clear_mem()

        b_map = _token_str_map_fixed(tok, E_base_cpu.shape[0])
        o_map = _token_str_map_fixed(olmo_tok, E_olmo.shape[0])
        sh_strs = [s for s in o_map if s in b_map and b_map[s] not in excl_multidigit_only]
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
        e_dig_raw = round(energy_in_subspace_raw(M_omp_nm, U_digit), 5)
        e_dig_proj = round(energy_in_subspace_raw(M_omp_proj, U_digit), 5)
        del E_olmo, olmo_tok
        clear_mem()

        num_t = torch.tensor(num_ids, dtype=torch.long, device=device)
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[num_t] = M_omp_nm.to(device=device, dtype=torch.bfloat16)
        r_raw = _generate_gsm8k_with_termination(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=125)
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)
            mod.get_input_embeddings().weight[num_t] = M_omp_proj.to(device=device, dtype=torch.bfloat16)
        r_proj = _generate_gsm8k_with_termination(mod, enc_gsm, g_gsm, dec_fn, eos_l, pad_id, device, ban_t=None, bs=125)
        with torch.no_grad():
            mod.get_input_embeddings().weight.copy_(E_orig_dev)

        mc_full = _paired_mcnemar_exact(r_proj["hits"], r_raw["hits"])
        idx_excl = list(range(0, 250)) + list(range(550, len(gsm_all)))
        mc_excl = _paired_mcnemar_exact([r_proj["hits"][i] for i in idx_excl], [r_raw["hits"][i] for i in idx_excl])
        diff_all = np.asarray(r_proj["hits"], dtype=float) - np.asarray(r_raw["hits"], dtype=float)
        rng = np.random.default_rng(2027)
        b1 = diff_all[:250][rng.integers(0, 250, size=(10000, 250))].mean(axis=1) * 100.0
        b2 = diff_all[250:][rng.integers(0, len(diff_all) - 250, size=(10000, len(diff_all) - 250))].mean(axis=1) * 100.0
        het_lo, het_hi = np.percentile(b1 - b2, [2.5, 97.5])
        print(
            f"  [Z30B2 TrueNoTestList n=1319] E_dig={e_dig_raw:.4f}->{e_dig_proj:.4f} | "
            f"Raw={r_raw['acc_pct']:.2f}% (excl1019={r_raw['excl_250_550_acc_pct']:.2f}%) -> "
            f"Proj={r_proj['acc_pct']:.2f}% (excl1019={r_proj['excl_250_550_acc_pct']:.2f}%) | "
            f"Full McNemar={mc_full['wins']}-{mc_full['losses']} ({mc_full['diff_pp']:+.2f}pp, p={mc_full['mcnemar_p']:.2e}) | "
            f"Excl1019={mc_excl['wins']}-{mc_excl['losses']} ({mc_excl['diff_pp']:+.2f}pp, p={mc_excl['mcnemar_p']:.2e})",
            flush=True,
        )
        blk2.update({
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "n_items": len(gsm_all),
            "n_anchors_multidigit_only_excl": int(len(sh_strs)),
            "E_dig_raw": e_dig_raw,
            "E_dig_proj": e_dig_proj,
            "omp16_raw": r_raw,
            "omp16_projdigit": r_proj,
            "mcnemar_full1319": mc_full,
            "mcnemar_excl1019": mc_excl,
            "gain_heterogeneity_250_vs_1069": {
                "gain_prefix250_pp": round(float(diff_all[:250].mean() * 100.0), 2),
                "gain_rest1069_pp": round(float(diff_all[250:].mean() * 100.0), 2),
                "diff_pp": round(float((diff_all[:250].mean() - diff_all[250:].mean()) * 100.0), 2),
                "ci95_lo_pp": round(float(het_lo), 2),
                "ci95_hi_pp": round(float(het_hi), 2),
            },
            "elapsed_sec": round(time.time() - t2, 1),
            "_done": True,
        })
        _save(results)
        del mod, tok, E_orig_dev
        clear_mem()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, default="ALL", choices=["ALL", "A", "B", "B2", "C", "BC"])
    args = parser.parse_args()

    device = torch.device("cuda")
    results = _load()
    gsm_all = load_full_gsm8k_1319()

    if args.part in ("ALL", "A"):
        run_part_a_fp32_master_cpt(results, gsm_all, device)
    if args.part in ("ALL", "BC", "B"):
        run_part_b_full_gsm8k_notestlist(results, gsm_all, device)
    if args.part in ("ALL", "BC", "B2"):
        run_part_b2_true_shared_notestlist(results, gsm_all, device)
    if args.part in ("ALL", "BC", "C"):
        run_part_c_mbpp_term_audit(results, device)

    print(f"\n[Z30] ALL REQUESTED PARTS COMPLETE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
