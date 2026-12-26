#!/usr/bin/env python3
"""
Higher Input-Embedding Learning Rate (5x / 10x) & Two-Stage Warmup Ablation
==============================================================================
Directly tests whether using a 5x-10x higher learning rate on input embeddings
E_in or a standard two-stage frozen-backbone embedding warmup resolves sparse
multi-digit input collisions on Llama-3.2-3B-Instruct (OLMo-2 target-row-free
OMP-16, seed=2028 mixed 5M-token stream, eff_bs=65,536, GSM8K [0:250] bs=125).

Exact 4 matched 5M-token arms (reusing matched 1x seed=2028 baselines from industrial_cpt_scaling):
  1. raw_embed_lr_5x        : Raw OMP-16, E_in peak LR = 1.0e-4 (5x), rest = 2.0e-5 (1x)
  2. raw_embed_lr_10x       : Raw OMP-16, E_in peak LR = 2.0e-4 (10x), rest = 2.0e-5 (1x)
  3. proj_embed_lr_10x      : ProjDigit,  E_in peak LR = 2.0e-4 (10x), rest = 2.0e-5 (1x)
  4. raw_2stage_embed_warmup: Raw OMP-16, Stage 1 (0->1M) freeze backbone & W_U,
                              train only E_in at 2.0e-4 (10x); Stage 2 (1M->5M)
                              unfreeze all params on disjoint stream[stage1_end_tok:]
                              with fresh AdamW at global 2.0e-5 (1x).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer

from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, norm_num
from cpt_bridge import eval_gsm8k_detailed
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    zero_oracle_proj_out_U,
)
from industrial_cpt_scaling import (
    build_olmo2_to_llama32_omp16_num_rows,
    build_shuffled_cpt_stream,
    compute_exact_token_update_stats,
)

OUT_JSON = OUT_DIR / "higher_embed_lr_ablation_results.json"
CKPTS = [0, 1_000_000, 2_000_000, 5_000_000]
BASE_LR = 2e-5
SEQ_LEN = 1024
MICRO_BS = 8
GRAD_ACCUM = 8
EFF_BS_TOKENS = SEQ_LEN * MICRO_BS * GRAD_ACCUM  # 65,536


def _resolve_result_json(filename: str) -> Path:
    candidates = [
        OUT_DIR / filename,
        ROOT.parent / "results" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {filename} in {[str(c) for c in candidates]}")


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


def _untie_embeddings_if_needed(mod) -> None:
    if getattr(mod.config, "tie_word_embeddings", False) or (
        mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr()
    ):
        mod.lm_head.weight = torch.nn.Parameter(mod.get_input_embeddings().weight.detach().clone())
        mod.config.tie_word_embeddings = False
    assert (
        mod.get_input_embeddings().weight.data_ptr() != mod.get_output_embeddings().weight.data_ptr()
    ), "Failed to untie embed_tokens and lm_head!"


def _build_param_groups(
    mod,
    base_lr: float,
    embed_lr_mult: float,
    train_mode: str,
) -> Tuple[List[Dict], List[torch.nn.Parameter], Dict]:
    """
    Build AdamW parameter groups with exact per-group LR multipliers.
      - train_mode == "full":
          group 0: [embed_tokens.weight] with lr_mult = embed_lr_mult
          group 1: all other parameters (including untied lm_head.weight) with lr_mult = 1.0
      - train_mode == "embed_only":
          group 0: [embed_tokens.weight] with lr_mult = embed_lr_mult (all other params frozen)
    """
    embed_w = mod.get_input_embeddings().weight
    lm_head_w = mod.get_output_embeddings().weight
    assert id(embed_w) != id(lm_head_w) and embed_w.data_ptr() != lm_head_w.data_ptr(), (
        "Input and output embeddings must be untied before building param groups!"
    )

    if train_mode == "full":
        for p in mod.parameters():
            p.requires_grad = True
        other_params = [p for p in mod.parameters() if p.requires_grad and id(p) != id(embed_w)]
        param_groups = [
            {"name": "embed_in", "params": [embed_w], "lr": base_lr * embed_lr_mult, "lr_mult": float(embed_lr_mult)},
            {"name": "other_params", "params": other_params, "lr": base_lr * 1.0, "lr_mult": 1.0},
        ]
        trainable = [embed_w] + other_params
        assert any(id(p) == id(lm_head_w) for p in other_params), "lm_head.weight must be in 1x other_params group!"
    elif train_mode == "embed_only":
        for p in mod.parameters():
            p.requires_grad = False
        embed_w.requires_grad = True
        param_groups = [
            {"name": "embed_in", "params": [embed_w], "lr": base_lr * embed_lr_mult, "lr_mult": float(embed_lr_mult)},
        ]
        trainable = [embed_w]
        assert not lm_head_w.requires_grad, "lm_head.weight must be frozen in embed_only mode!"
    else:
        raise ValueError(f"Unknown train_mode: {train_mode}")

    audit = {
        "train_mode": train_mode,
        "base_lr": base_lr,
        "embed_lr_mult": float(embed_lr_mult),
        "n_groups": len(param_groups),
        "groups": [
            {
                "name": pg["name"],
                "n_tensors": len(pg["params"]),
                "n_params": sum(p.numel() for p in pg["params"]),
                "lr_mult": pg["lr_mult"],
                "peak_lr": pg["lr"],
            }
            for pg in param_groups
        ],
        "total_trainable_params": sum(p.numel() for p in trainable),
    }
    return param_groups, trainable, audit


def run_chunked_cpt_loop_param_groups(
    mod,
    stream: List[int],
    token_checkpoints: List[int],
    eval_cb: Callable[[int, float, float], None],
    device: torch.device,
    base_lr: float = BASE_LR,
    embed_lr_mult: float = 1.0,
    seq_len: int = SEQ_LEN,
    micro_bs: int = MICRO_BS,
    grad_accum: int = GRAD_ACCUM,
    train_mode: str = "full",
    token_offset: int = 0,
    elapsed_offset_min: float = 0.0,
    warmup_frac: float = 0.05,
    min_warmup_steps: int = 1,
    verify_step1_ein_grad: bool = True,
    max_micro_steps_only: Optional[int] = None,
) -> Dict:
    """
    Memory-safe chunked LM-head cross-entropy CPT loop supporting per-group LR multipliers
    and both full-parameter and frozen-backbone E_in-only stages.
    Returns exact sequence/token cursor so a subsequent stage continues with zero token overlap.
    """
    param_groups, trainable, pg_audit = _build_param_groups(
        mod=mod,
        base_lr=base_lr,
        embed_lr_mult=embed_lr_mult,
        train_mode=train_mode,
    )
    embed_w = mod.get_input_embeddings().weight

    use_gc = (train_mode == "full") and (device.type == "cuda")
    if hasattr(mod, "gradient_checkpointing_enable"):
        if use_gc:
            mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            mod.gradient_checkpointing_disable()

    opt = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=0.01, fused=(device.type == "cuda"))

    n_seqs = (len(stream) - 1) // seq_len
    total_opt_steps = max(1, math.ceil(n_seqs / (micro_bs * grad_accum)))
    warmup_steps = max(min_warmup_steps, int(warmup_frac * total_opt_steps))
    sorted_ckpts = sorted(token_checkpoints)
    next_idx = 0
    seen_toks = 0
    step = 0
    seqs_consumed = 0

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
    step1_ein_grad_norm: Optional[float] = None
    t0 = time.time()

    for s0 in range(0, n_seqs, micro_bs):
        if sorted_ckpts and next_idx >= len(sorted_ckpts):
            break
        batch = [stream[bi * seq_len : (bi + 1) * seq_len + 1] for bi in range(s0, min(s0 + micro_bs, n_seqs))]
        if not batch:
            break
        t_batch = torch.tensor(batch, dtype=torch.long, device=device)
        inp, tgt = t_batch[:, :-1], t_batch[:, 1:]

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
        assert flat_h.requires_grad, "flat_h.requires_grad is False! Gradient path to E_in is broken!"
        flat_h.backward(h_leaf.grad)

        if verify_step1_ein_grad and n_micro == 0:
            assert embed_w.grad is not None, "Step-1 E_in.grad is None!"
            gnorm = float(embed_w.grad.detach().float().norm().item())
            step1_ein_grad_norm = round(gnorm, 6)
            assert math.isfinite(gnorm) and gnorm > 0.0, f"Step-1 E_in.grad norm invalid: {gnorm}"
            print(
                f"    [GradCheck {train_mode} | mult={embed_lr_mult:g}x] step1_micro0 E_in.grad.norm() = {gnorm:.6f} (>0 OK)",
                flush=True,
            )

        running_loss += loss_sum
        window_loss += loss_sum
        window_micro += 1
        n_micro += 1
        seqs_consumed = min(s0 + micro_bs, n_seqs)
        seen_toks += inp.numel()
        cum_toks = token_offset + seen_toks

        if max_micro_steps_only is not None and n_micro >= max_micro_steps_only:
            cur_base = _set_lr(step)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            break

        hit_ckpt = (next_idx < len(sorted_ckpts)) and (cum_toks >= sorted_ckpts[next_idx])
        if n_micro % grad_accum == 0 or hit_ckpt:
            cur_base = _set_lr(step)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                dt = max(1e-3, time.time() - t0)
                ein_lr = opt.param_groups[0]["lr"]
                oth_lr = opt.param_groups[1]["lr"] if len(opt.param_groups) > 1 else 0.0
                print(
                    f"    [step {step:3d}/{total_opt_steps} | cum={cum_toks/1e6:5.2f}M | "
                    f"E_in_lr={ein_lr:.2e} | oth_lr={oth_lr:.2e} | "
                    f"loss={window_loss/max(1,window_micro):.4f} | {seen_toks/dt:,.0f} tok/s]",
                    flush=True,
                )
                window_loss = 0.0
                window_micro = 0

        if hit_ckpt:
            ckpt_tok = sorted_ckpts[next_idx]
            mean_l = round(running_loss / max(1, n_micro), 4)
            elapsed_m = round(elapsed_offset_min + (time.time() - t0) / 60.0, 2)
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            eval_cb(ckpt_tok, mean_l, elapsed_m)
            next_idx += 1
            if next_idx >= len(sorted_ckpts):
                break
            mod.train()
            if use_gc and hasattr(mod, "gradient_checkpointing_enable"):
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    elapsed_total_min = round((time.time() - t0) / 60.0, 2)
    del opt
    clear_mem()
    return {
        "param_group_audit": pg_audit,
        "seqs_consumed": seqs_consumed,
        "tokens_consumed": seen_toks,
        "next_stream_token_idx": seqs_consumed * seq_len,
        "opt_steps_run": step,
        "total_opt_steps_planned": total_opt_steps,
        "warmup_steps": warmup_steps,
        "step1_ein_grad_norm": step1_ein_grad_norm,
        "stage_elapsed_min": elapsed_total_min,
    }


def _compute_geometry_and_displacement(
    mod,
    num_tid_t: torch.Tensor,
    shared_tid_t: torch.Tensor,
    E_in_num_0_cpu: torch.Tensor,
    W_U_num_0_cpu: torch.Tensor,
    E_ex_num_cpu: torch.Tensor,
    E_in_sh_0_cpu: torch.Tensor,
    W_U_sh_0_cpu: torch.Tensor,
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

        e_dig = energy_in_subspace_raw(cur_ein_num, U_digit)
        cos_ex_num = float(F.cosine_similarity(cur_ein_num, E_ex_num_cpu, dim=-1).mean().item())
        cos_init_num = float(F.cosine_similarity(cur_ein_num, E_in_num_0_cpu, dim=-1).mean().item())

        cur_ein_sh = E_live[shared_tid_t].detach().float().cpu()
        cur_wu_sh = W_live[shared_tid_t].detach().float().cpu()
        ein_sh_diff = (cur_ein_sh - E_in_sh_0_cpu).norm(dim=-1)
        ein_sh_rel = ein_sh_diff / E_in_sh_0_cpu.norm(dim=-1).clamp_min(1e-8)
        wu_sh_diff = (cur_wu_sh - W_U_sh_0_cpu).norm(dim=-1)
        wu_sh_rel = wu_sh_diff / W_U_sh_0_cpu.norm(dim=-1).clamp_min(1e-8)
        cos_init_sh = float(F.cosine_similarity(cur_ein_sh, E_in_sh_0_cpu, dim=-1).mean().item())

    return {
        "E_dig": round(e_dig, 5),
        "cos_to_exact_num": round(cos_ex_num, 5),
        "cos_to_init_num": round(cos_init_num, 5),
        "med_ein_num_l2_disp": round(float(ein_num_diff.median().item()), 6),
        "med_ein_num_rel_disp": round(float(ein_num_rel.median().item()), 6),
        "med_wu_num_l2_disp": round(float(wu_num_diff.median().item()), 6),
        "med_wu_num_rel_disp": round(float(wu_num_rel.median().item()), 6),
        "med_ein_shared_l2_disp": round(float(ein_sh_diff.median().item()), 6),
        "med_ein_shared_rel_disp": round(float(ein_sh_rel.median().item()), 6),
        "med_wu_shared_rel_disp": round(float(wu_sh_rel.median().item()), 6),
        "cos_to_init_shared": round(cos_init_sh, 6),
    }


def _load_reference_baselines() -> Dict:
    scaling_path = _resolve_result_json("industrial_cpt_scaling_results.json")
    exposure_path = _resolve_result_json("frequency_controlled_exposure_results.json")
    scaling_res = json.loads(scaling_path.read_text(encoding="utf-8"))
    exposure_res = json.loads(exposure_path.read_text(encoding="utf-8"))

    s28 = scaling_res["multiseed_5m_omp"]["seed_2028"]
    exposure_low_ref = exposure_res["frequency_controlled_exposure"]["low_exp_raw_ref"]

    raw_1x = {}
    proj_1x = {}
    for c in CKPTS:
        k = str(c)
        r_ck = s28["raw_omp16"]["checkpoints"][k]
        p_ck = s28["proj_digit"]["checkpoints"][k]
        lo_ck = exposure_low_ref["checkpoints"][k]
        assert len(r_ck["hits"]) == 250 and len(p_ck["hits"]) == 250
        raw_1x[k] = {
            "tokens": c,
            "acc_pct": r_ck["acc_pct"],
            "strict_hash_pct": r_ck.get("strict_hash_pct"),
            "E_dig": lo_ck.get("E_dig", r_ck.get("E_dig")),
            "med_ein_num_rel_disp": lo_ck.get("med_ein_rel_disp"),
            "med_wu_num_rel_disp": lo_ck.get("med_wu_rel_disp"),
            "cos_to_exact_num": lo_ck.get("cos_to_exact_num"),
            "med_opt_steps_per_num": lo_ck.get("med_opt_steps_per_num"),
            "hits": r_ck["hits"],
        }
        proj_1x[k] = {
            "tokens": c,
            "acc_pct": p_ck["acc_pct"],
            "strict_hash_pct": p_ck.get("strict_hash_pct"),
            "E_dig": p_ck.get("E_dig"),
            "hits": p_ck["hits"],
        }

    return {
        "source_industrial_cpt": scaling_path.name,
        "source_exposure_ctrl": exposure_path.name,
        "raw_omp16_1x": raw_1x,
        "proj_digit_1x": proj_1x,
        "paired_1x_proj_vs_raw": s28["paired_mcnemar_proj_vs_raw"],
    }


def _compute_all_contrasts(results: Dict) -> Dict:
    ref = results["reference_1x_baselines"]
    arms = results["arms"]
    needed = ["raw_embed_lr_5x", "raw_embed_lr_10x", "proj_embed_lr_10x", "raw_2stage_embed_warmup"]
    if not all(a in arms and all(str(c) in arms[a].get("checkpoints", {}) for c in CKPTS) for a in needed):
        return {}

    pairs = [
        ("raw_5x_vs_raw_1x", lambda k: arms["raw_embed_lr_5x"]["checkpoints"][k]["hits"], lambda k: ref["raw_omp16_1x"][k]["hits"]),
        ("raw_10x_vs_raw_1x", lambda k: arms["raw_embed_lr_10x"]["checkpoints"][k]["hits"], lambda k: ref["raw_omp16_1x"][k]["hits"]),
        ("raw_2stage_vs_raw_1x", lambda k: arms["raw_2stage_embed_warmup"]["checkpoints"][k]["hits"], lambda k: ref["raw_omp16_1x"][k]["hits"]),
        ("proj_10x_vs_raw_10x", lambda k: arms["proj_embed_lr_10x"]["checkpoints"][k]["hits"], lambda k: arms["raw_embed_lr_10x"]["checkpoints"][k]["hits"]),
        ("proj_1x_vs_raw_5x", lambda k: ref["proj_digit_1x"][k]["hits"], lambda k: arms["raw_embed_lr_5x"]["checkpoints"][k]["hits"]),
        ("proj_1x_vs_raw_10x", lambda k: ref["proj_digit_1x"][k]["hits"], lambda k: arms["raw_embed_lr_10x"]["checkpoints"][k]["hits"]),
        ("proj_1x_vs_raw_2stage", lambda k: ref["proj_digit_1x"][k]["hits"], lambda k: arms["raw_2stage_embed_warmup"]["checkpoints"][k]["hits"]),
        ("proj_10x_vs_proj_1x", lambda k: arms["proj_embed_lr_10x"]["checkpoints"][k]["hits"], lambda k: ref["proj_digit_1x"][k]["hits"]),
    ]

    out = {}
    for cname, fn_a, fn_b in pairs:
        out[cname] = {}
        for c in CKPTS:
            k = str(c)
            out[cname][k] = _paired_mcnemar_exact(fn_a(k), fn_b(k))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Verify baseline loading, param groups, and Stage-1 E_in grad > 0 without running full 5M arms.")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["raw_embed_lr_5x", "raw_embed_lr_10x", "proj_embed_lr_10x", "raw_2stage_embed_warmup"],
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    print(f"[HigherLR] Starting higher-LR ablation | device={device} | dry_run={args.dry_run}", flush=True)

    # 1. Load & verify exact 1x seed=2028 reference baselines
    ref_baselines = _load_reference_baselines()
    print(
        "  [LR-Ablation Ref 1x Loaded] "
        f"raw_1x={[ref_baselines['raw_omp16_1x'][str(c)]['acc_pct'] for c in CKPTS]} | "
        f"proj_1x={[ref_baselines['proj_digit_1x'][str(c)]['acc_pct'] for c in CKPTS]}",
        flush=True,
    )

    # 2. Load GSM8K [0:250], Llama-3.2-3B tokenizer/base weights, num_ids, U_digit, shared_ids
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    mp_l32 = resolve_model_id("meta-llama/Llama-3.2-3B-Instruct")
    tok_l32 = AutoTokenizer.from_pretrained(mp_l32, local_files_only=LOCAL_FILES_ONLY)
    stream_info = build_shuffled_cpt_stream(tok_l32, target_tokens=5_000_000, seed=2028, mix_mode="mixed")
    stream = stream_info["tokens"]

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

    # Deterministic 4,096 shared non-numeric token IDs
    excl = set(num_ids) | set(sd_ids) | set(tok_l32.all_special_ids)
    cand_shared = [
        tid
        for tid in range(Vlim)
        if tid not in excl and (s := decode_piece_surface_fixed(tok_l32, tid)) and "\ufffd" not in s
    ]
    shared_ids = sorted(random.Random(2028).sample(cand_shared, 4096))
    assert len(num_ids) == 1100 and len(shared_ids) == 4096 and set(num_ids).isdisjoint(shared_ids)

    upd_by_ckpt = {str(c): compute_exact_token_update_stats(stream, num_ids, c, EFF_BS_TOKENS) for c in CKPTS}
    print(
        f"  [LR-Ablation Stream] len={len(stream):,} unique={stream_info['unique_tokens']:,} "
        f"5M_med_steps={upd_by_ckpt['5000000']['median_opt_steps']} "
        f"5M_med_occ={upd_by_ckpt['5000000']['median_occ']}",
        flush=True,
    )

    # Dry-run pre-flight checks on real model (verifies param groups, LR ratios, AND Stage-1 non-zero E_in grad!)
    if args.dry_run:
        print("\n[LR-Ablation DRY-RUN] Verifying model untying, 5x/10x param groups, and Stage-1 E_in grad > 0...", flush=True)
        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        _untie_embeddings_if_needed(mod)

        for mult in [5.0, 10.0]:
            pgs, tr, aud = _build_param_groups(mod, base_lr=BASE_LR, embed_lr_mult=mult, train_mode="full")
            assert len(pgs) == 2
            assert math.isclose(pgs[0]["lr"], BASE_LR * mult, rel_tol=1e-9)
            assert math.isclose(pgs[1]["lr"], BASE_LR, rel_tol=1e-9)
            assert pgs[0]["params"][0].shape == mod.get_input_embeddings().weight.shape
            print(f"  [DRY-RUN OK] full {mult:g}x: {aud['groups']}", flush=True)

        # Verify Stage-1 embed_only 1-micro-step produces finite non-zero E_in.grad and zero change to W_U/backbone
        wu_before = mod.get_output_embeddings().weight.detach().clone()
        e_before = mod.get_input_embeddings().weight.detach().clone()
        st1_info = run_chunked_cpt_loop_param_groups(
            mod=mod,
            stream=stream[: SEQ_LEN * 16 + 1],
            token_checkpoints=[],
            eval_cb=lambda *_: None,
            device=device,
            base_lr=BASE_LR,
            embed_lr_mult=10.0,
            train_mode="embed_only",
            warmup_frac=0.05,
            min_warmup_steps=1,
            verify_step1_ein_grad=True,
            max_micro_steps_only=1,
        )
        wu_delta = float((mod.get_output_embeddings().weight.detach() - wu_before).abs().max().item())
        e_delta = float((mod.get_input_embeddings().weight.detach() - e_before).abs().max().item())
        assert wu_delta == 0.0, f"W_U moved during frozen Stage-1 warmup: {wu_delta}"
        assert e_delta > 0.0, f"E_in did NOT move during Stage-1 warmup: {e_delta}"
        print(
            f"  [DRY-RUN OK] Stage-1 embed_only 1-step check PASSED! "
            f"step1_ein_grad_norm={st1_info['step1_ein_grad_norm']} | "
            f"max|dE_in|={e_delta:.6f} (>0) | max|dW_U|={wu_delta:.6f} (==0)",
            flush=True,
        )
        # Also verify Stage-2 full 1-micro-step + eval runs cleanly with no grad/hook error
        st2_info = run_chunked_cpt_loop_param_groups(
            mod=mod,
            stream=stream[SEQ_LEN * 16 : SEQ_LEN * 32 + 1],
            token_checkpoints=[],
            eval_cb=lambda *_: None,
            device=device,
            base_lr=BASE_LR,
            embed_lr_mult=10.0,
            train_mode="full",
            verify_step1_ein_grad=True,
            max_micro_steps_only=1,
        )
        wu_delta_2 = float((mod.get_output_embeddings().weight.detach() - wu_before).abs().max().item())
        assert wu_delta_2 > 0.0, "W_U did NOT move during full 10x step!"
        print(
            f"  [DRY-RUN OK] Full 10x 1-step check PASSED! "
            f"step1_ein_grad_norm={st2_info['step1_ein_grad_norm']} | max|dW_U|={wu_delta_2:.6f} (>0)",
            flush=True,
        )
        if device.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"  [DRY-RUN OK] Stage-1 peak CUDA memory = {peak_gb:.2f} GB", flush=True)
        del mod
        clear_mem()
        print("\n[LR-Ablation DRY-RUN] ALL PRE-FLIGHT CHECKS PASSED!", flush=True)
        return

    # 3. Full GPU run
    results = _load()
    results["experiment"] = "higher_embed_lr_ablation"
    results["model"] = "meta-llama/Llama-3.2-3B-Instruct"
    results["seed"] = 2028
    results["mix_mode"] = "mixed"
    results["base_lr"] = BASE_LR
    results["eff_bs_tokens"] = EFF_BS_TOKENS
    results["n_num_ids"] = len(num_ids)
    results["n_shared_ids"] = len(shared_ids)
    results["stream_meta"] = {k: v for k, v in stream_info.items() if k != "tokens"}
    results["token_updates_by_ckpt"] = upd_by_ckpt
    results["reference_1x_baselines"] = ref_baselines
    arms_store = results.setdefault("arms", {})

    print("  [EXP] Building exact OLMo-2 -> Llama-3.2-3B target-row-free OMP-16 rows...", flush=True)
    M_raw, omp_audit = build_olmo2_to_llama32_omp16_num_rows(tok_l32, E_base_l32, num_ids, device)
    M_proj = zero_oracle_proj_out_U(M_raw, U_digit)
    e_dig_raw = round(energy_in_subspace_raw(M_raw, U_digit), 5)
    e_dig_proj = round(energy_in_subspace_raw(M_proj, U_digit), 5)
    cos_raw = round(float(F.cosine_similarity(M_raw, E_ex_num, dim=-1).mean().item()), 4)
    cos_proj = round(float(F.cosine_similarity(M_proj, E_ex_num, dim=-1).mean().item()), 4)
    results["omp16_audit"] = {
        **omp_audit,
        "E_dig_raw": e_dig_raw,
        "E_dig_proj": e_dig_proj,
        "cos_raw": cos_raw,
        "cos_proj": cos_proj,
    }
    print(
        f"  [LR-Ablation Init Audit] M_raw: E_dig={e_dig_raw:.5f}, cos={cos_raw:.4f} | "
        f"M_proj: E_dig={e_dig_proj:.5f}, cos={cos_proj:.4f}",
        flush=True,
    )
    assert abs(e_dig_raw - 0.38122) < 0.002, f"Unexpected M_raw E_dig: {e_dig_raw}"
    assert e_dig_proj < 1e-4, f"Unexpected M_proj E_dig: {e_dig_proj}"
    _save(results)

    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)
    shared_tid_t = torch.tensor(shared_ids, dtype=torch.long, device=device)
    enc_prompts = [tok_l32.encode(p, add_special_tokens=True) for p in p_gsm]

    arm_configs = {
        "raw_embed_lr_5x": {"init": M_raw, "kind": "single_stage", "embed_lr_mult": 5.0},
        "raw_embed_lr_10x": {"init": M_raw, "kind": "single_stage", "embed_lr_mult": 10.0},
        "proj_embed_lr_10x": {"init": M_proj, "kind": "single_stage", "embed_lr_mult": 10.0},
        "raw_2stage_embed_warmup": {"init": M_raw, "kind": "two_stage", "embed_lr_mult": 10.0},
    }

    t_all_start = time.time()
    for arm_name in args.arms:
        cfg = arm_configs[arm_name]
        a_dict = arms_store.setdefault(arm_name, {})
        if a_dict.get("_done") and all(str(c) in a_dict.get("checkpoints", {}) for c in CKPTS):
            print(f"\n[SKIP] {arm_name} already completed.", flush=True)
            continue
        a_dict["_done"] = False
        a_dict["kind"] = cfg["kind"]
        a_dict["embed_lr_mult"] = cfg["embed_lr_mult"]

        print("\n" + "=" * 78, flush=True)
        print(f"[EXP] Starting arm: {arm_name} (kind={cfg['kind']}, embed_lr_mult={cfg['embed_lr_mult']}x)", flush=True)
        print("=" * 78, flush=True)

        mod = AutoModelForCausalLM.from_pretrained(mp_l32, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
        _untie_embeddings_if_needed(mod)
        eos_l = _get_all_base_eos_ids(mod, tok_l32, Vb)
        pad_id = tok_l32.pad_token_id if isinstance(tok_l32.pad_token_id, int) else eos_l[0]

        with torch.no_grad():
            mod.get_input_embeddings().weight[num_tid_t] = cfg["init"].to(device=device, dtype=dtype)
            E_in_num_0_cpu = mod.get_input_embeddings().weight[num_tid_t].detach().float().cpu().clone()
            W_U_num_0_cpu = mod.get_output_embeddings().weight[num_tid_t].detach().float().cpu().clone()
            E_in_sh_0_cpu = mod.get_input_embeddings().weight[shared_tid_t].detach().float().cpu().clone()
            W_U_sh_0_cpu = mod.get_output_embeddings().weight[shared_tid_t].detach().float().cpu().clone()

        ck_store = a_dict.setdefault("checkpoints", {})

        def _do_eval(ck_tok: int, mean_loss: float, elapsed_min: float) -> None:
            mod.eval()
            if hasattr(mod, "gradient_checkpointing_disable"):
                mod.gradient_checkpointing_disable()
            geom = _compute_geometry_and_displacement(
                mod=mod,
                num_tid_t=num_tid_t,
                shared_tid_t=shared_tid_t,
                E_in_num_0_cpu=E_in_num_0_cpu,
                W_U_num_0_cpu=W_U_num_0_cpu,
                E_ex_num_cpu=E_ex_num,
                E_in_sh_0_cpu=E_in_sh_0_cpu,
                W_U_sh_0_cpu=W_U_sh_0_cpu,
                U_digit=U_digit,
            )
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
            u_st = upd_by_ckpt[str(ck_tok)]
            ov_ext = round(float(ev.get("ov5_pct", 0.0) + ev.get("shext_pct", 0.0)), 2)
            ck_store[str(ck_tok)] = {
                "tokens": ck_tok,
                "acc_pct": ev["acc_pct"],
                "strict_hash_pct": ev.get("strict_hash_pct"),
                "over_ext_pct": ov_ext,
                "ov5_pct": ev.get("ov5_pct"),
                "shext_pct": ev.get("shext_pct"),
                "trunc_pct": ev.get("trunc_pct"),
                "mean_loss": round(mean_loss, 4),
                "elapsed_min": round(elapsed_min, 2),
                "med_opt_steps_per_num": u_st["median_opt_steps"],
                "med_occ_per_num": u_st["median_occ"],
                "pct_untouched_num": u_st["pct_untouched"],
                **geom,
                "hits": ev["hits"],
            }
            print(
                f"    [LR-Ablation {arm_name} @ {ck_tok/1e6:3.1f}M] "
                f"acc={ev['acc_pct']:5.1f}% (strict {ev.get('strict_hash_pct', 0):4.1f}%) | "
                f"E_dig={geom['E_dig']:.5f} | cos_ex={geom['cos_to_exact_num']:.4f} | "
                f"dEin_num={geom['med_ein_num_rel_disp']*100:5.2f}% | "
                f"dWU_num={geom['med_wu_num_rel_disp']*100:5.2f}% | "
                f"dEin_sh={geom['med_ein_shared_rel_disp']*100:5.2f}% (cos_sh={geom['cos_to_init_shared']:.5f}) | "
                f"{elapsed_min:.1f}m",
                flush=True,
            )
            _save(results)

        _do_eval(0, 0.0, 0.0)

        if cfg["kind"] == "single_stage":
            loop_meta = run_chunked_cpt_loop_param_groups(
                mod=mod,
                stream=stream,
                token_checkpoints=[1_000_000, 2_000_000, 5_000_000],
                eval_cb=_do_eval,
                device=device,
                base_lr=BASE_LR,
                embed_lr_mult=cfg["embed_lr_mult"],
                seq_len=SEQ_LEN,
                micro_bs=MICRO_BS,
                grad_accum=GRAD_ACCUM,
                train_mode="full",
                token_offset=0,
                elapsed_offset_min=0.0,
                warmup_frac=0.05,
                min_warmup_steps=1,
                verify_step1_ein_grad=True,
            )
            a_dict["loop_meta"] = loop_meta
        else:
            # Two-stage frozen-backbone warmup (0 -> 1M: E_in only @ 10x; 1M -> 5M: full @ 1x on disjoint stream)
            # Slice stage-1 stream cleanly to ~1M + 16k buffer so cosine decays over Stage 1 (0 -> 1M)
            st1_target_seqs = math.ceil(1_000_000 / SEQ_LEN)  # 977 seqs -> 984 seqs (123 micro-batches of 8)
            st1_micro_aligned_seqs = math.ceil(st1_target_seqs / MICRO_BS) * MICRO_BS  # 984 seqs = 1,007,616 tokens
            st1_stream = stream[: st1_micro_aligned_seqs * SEQ_LEN + 1]
            print(
                f"  [Stage 1] E_in-only warmup 0 -> 1M (seqs={st1_micro_aligned_seqs}, "
                f"peak E_in LR={BASE_LR * 10.0:.1e}, frozen backbone & W_U)",
                flush=True,
            )
            st1_meta = run_chunked_cpt_loop_param_groups(
                mod=mod,
                stream=st1_stream,
                token_checkpoints=[1_000_000],
                eval_cb=_do_eval,
                device=device,
                base_lr=BASE_LR,
                embed_lr_mult=10.0,
                seq_len=SEQ_LEN,
                micro_bs=MICRO_BS,
                grad_accum=GRAD_ACCUM,
                train_mode="embed_only",
                token_offset=0,
                elapsed_offset_min=0.0,
                warmup_frac=0.05,
                min_warmup_steps=1,
                verify_step1_ein_grad=True,
            )
            st1_end_tok = st1_meta["next_stream_token_idx"]
            st1_seen_toks = st1_meta["tokens_consumed"]
            assert st1_end_tok == st1_seen_toks, f"Token cursor mismatch: {st1_end_tok} vs {st1_seen_toks}"
            assert ck_store["1000000"]["med_wu_num_rel_disp"] == 0.0, "W_U changed during frozen Stage 1!"
            assert ck_store["1000000"]["med_ein_num_rel_disp"] > 0.0, "E_in failed to move during Stage 1!"

            st2_stream = stream[st1_end_tok:]
            print(
                f"  [Stage 2] Full-param unfreeze 1M -> 5M (disjoint start_tok={st1_end_tok:,}, "
                f"remaining={len(st2_stream):,}, fresh AdamW global LR={BASE_LR:.1e})",
                flush=True,
            )
            st2_meta = run_chunked_cpt_loop_param_groups(
                mod=mod,
                stream=st2_stream,
                token_checkpoints=[2_000_000, 5_000_000],
                eval_cb=_do_eval,
                device=device,
                base_lr=BASE_LR,
                embed_lr_mult=1.0,
                seq_len=SEQ_LEN,
                micro_bs=MICRO_BS,
                grad_accum=GRAD_ACCUM,
                train_mode="full",
                token_offset=st1_seen_toks,
                elapsed_offset_min=st1_meta["stage_elapsed_min"],
                warmup_frac=0.05,
                min_warmup_steps=1,
                verify_step1_ein_grad=True,
            )
            a_dict["loop_meta"] = {
                "stage1": st1_meta,
                "stage2": st2_meta,
                "stage1_end_tok": st1_end_tok,
                "zero_token_overlap": True,
                "total_elapsed_min": round(st1_meta["stage_elapsed_min"] + st2_meta["stage_elapsed_min"], 2),
            }

        a_dict["_done"] = True
        _save(results)
        del mod
        clear_mem()

    # 4. Exact paired McNemar contrasts across all checkpoints
    contrasts = _compute_all_contrasts(results)
    if contrasts:
        results["paired_mcnemar_contrasts"] = contrasts
        results["total_wall_min"] = round((time.time() - t_all_start) / 60.0, 2)
        results["_done"] = True
        _save(results)
        print("\n" + "=" * 78, flush=True)
        print("[LR-Ablation SUMMARY — PAIRED McNEMAR CONTRASTS AT 1M / 2M / 5M]", flush=True)
        print("=" * 78, flush=True)
        for cname, cdict in contrasts.items():
            parts_str = " | ".join(
                f"{int(k)/1e6:.0f}M: {v['acc_a_pct']:.1f} vs {v['acc_b_pct']:.1f} "
                f"({v['diff_pp']:+.1f}pp, {v['wins']}-{v['losses']}, p={v['mcnemar_p']:.4g})"
                for k, v in cdict.items()
                if int(k) > 0
            )
            print(f"  {cname:24s}: {parts_str}", flush=True)

    print("\n[EXP] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
