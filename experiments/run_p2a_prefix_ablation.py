#!/usr/bin/env python3
"""Astra P2-A: Prefix-Trie Soft Posterior vs. One-Hot Fallback Audit & Controlled Ablation.

Directly resolves Astra R2 §5.3 & P2-A under the EXACT Table 3A / Exp B Finer-Split protocol
(Llama-3.1-8B-Instruct -> Qwen2.5-7B-Instruct, 0%-math FineWeb-Edu prose, 2.46M tokens,
batch=4, seq_len=384, 1,600 steps, lr=2e-5, Top-2 + Emb, seed=42):

  Phase 1 (Fallback & Posterior Audit):
    Audits the exact 1,600 training batches (6,400 sequences) separately for:
      - split-start positions (j = 1, p_1 = empty bytes)
      - internal continuation positions (j >= 2, p_j != empty bytes)
    Recording exact fallback trigger rate (mass(A(p)) <= 1e-9), non-empty teacher mass,
    and posterior entropy H(Q_D).

  Phase 2 (Controlled 2-Arm Ablation on all 22,930 Official A-Main Items + C1 Direct Probe):
    1. strict_soft_nofallback:
         Identical to LOOP-Align Pure-Distill (lambda_sp=1, lambda_sync=1, lambda_ce=0),
         EXCEPT any split position where A(p) carries mass <= 1e-9 is strictly SKIPPED
         (0% hard-label fallback anywhere in the objective!).
    2. matched_split_hard_ce:
         Identical to LOOP-Align Pure-Distill (Top-2 + Emb, identical full-vocab L_sync=1.0
         outside S, lambda_ce=0 outside S), EXCEPT on the exact same split positions S,
         replaces soft strict-extension posterior Q_D(.|p) with the 1-hot observed donor
         token delta(d_gold).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

if Path(os.environ.get("HF_HOME", "")).exists():
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", ""))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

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
)
from loop_align.losses import full_vocab_projected_kl_loss, prefix_posterior_kl_loss
from loop_align.trainer import _forward_hidden_and_logits
from experiments.acl_benchmarks import run_extra_acl_suite
from experiments.pilot_01_fullswap_and_split import (
    build_vocab_mapping,
    evaluate_gsm8k,
    load_gsm8k_eval,
    load_multilingual_corpus,
    resolve_hf_model,
    save_json_atomic,
)
from experiments.run_v2_suite import (
    _enable_fp32_student_if_headroom,
    _set_grad_ckpt,
    _summarize_extra,
    make_cosine_scheduler,
)
from experiments.run_c1_continuation_probe import (
    _get_donor_digit_ids,
    build_diagnostic_suites,
    probe_model,
)


def _train_controlled_prefix_arm(
    mode: str,
    teacher_model: nn.Module,
    student_model: nn.Module,
    trainer: LoopAlignTrainer,
    aligned_pool: List[ByteAlignmentResult],
    prefix_teacher: PrefixTrieTeacher,
    b2d_map: torch.Tensor,
    n_steps: int,
    batch_seqs: int,
    seed: int,
    device: torch.device,
) -> Dict:
    """Train either 'strict_soft_nofallback' or 'matched_split_hard_ce' with exact audit counters."""
    assert mode in ("strict_soft_nofallback", "matched_split_hard_ce")
    use_fp32 = _enable_fp32_student_if_headroom(student_model, device, full_backbone=False)
    opt = trainer.prepare_stage2_optimizer(student_model)
    _set_grad_ckpt(student_model, bool(use_fp32))
    sched = make_cosine_scheduler(opt, n_steps)
    rng = random.Random(seed)
    b2d = b2d_map.to(device)
    use_amp = device.type == "cuda"

    audit = {
        "j1_total": 0, "j1_soft": 0, "j1_fallback": 0, "j1_mass_sum": 0.0, "j1_ent_sum": 0.0,
        "j2_total": 0, "j2_soft": 0, "j2_fallback": 0, "j2_mass_sum": 0.0, "j2_ent_sum": 0.0,
    }
    hist: List[Dict] = []
    t0 = time.time()

    for step in range(1, n_steps + 1):
        batch = [rng.choice(aligned_pool) for _ in range(batch_seqs)]
        valid_batch = [a for a in batch if len(a.donor_ids) >= 2]
        if not valid_batch:
            sched.step()
            continue

        student_model.train()
        opt.zero_grad(set_to_none=True)
        n_seqs = len(valid_batch)
        max_tb = max(len(a.base_ids) for a in valid_batch)
        max_td = max(len(a.donor_ids) for a in valid_batch)

        b_pad = torch.zeros((n_seqs, max_tb), dtype=torch.long, device=device)
        b_mask = torch.zeros((n_seqs, max_tb), dtype=torch.long, device=device)
        d_pad = torch.zeros((n_seqs, max_td), dtype=torch.long, device=device)
        d_mask = torch.zeros((n_seqs, max_td), dtype=torch.long, device=device)
        for bi, aln in enumerate(valid_batch):
            lb, ld = len(aln.base_ids), len(aln.donor_ids)
            b_pad[bi, :lb] = torch.tensor(aln.base_ids, dtype=torch.long, device=device)
            b_mask[bi, :lb] = 1
            d_pad[bi, :ld] = torch.tensor(aln.donor_ids, dtype=torch.long, device=device)
            d_mask[bi, :ld] = 1

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, z_base_all = _forward_hidden_and_logits(teacher_model, input_ids=b_pad, attention_mask=b_mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, z_stud_all = _forward_hidden_and_logits(student_model, input_ids=d_pad, attention_mask=d_mask)

        batch_total = torch.zeros((), dtype=torch.float32, device=device)
        sp_vals: List[float] = []
        sync_vals: List[float] = []
        has_grad = False

        for bi, aln in enumerate(valid_batch):
            lb, ld = len(aln.base_ids), len(aln.donor_ids)
            z_base = z_base_all[bi, :lb].float()
            z_stud = z_stud_all[bi, :ld].float()
            seq_total = torch.zeros((), dtype=torch.float32, device=device)
            split_pos_set = set()

            if aln.split_targets:
                stud_rows: List[torch.Tensor] = []
                targ_rows: List[torch.Tensor] = []
                hard_gold_ids: List[int] = []

                for b_pre, d_pre_list, d_sub, pref_list in aln.split_targets:
                    base_lg = z_base[b_pre]
                    if mode == "strict_soft_nofallback":
                        with torch.no_grad():
                            probs_all = torch.softmax(base_lg, dim=-1)
                            vals, idxs = torch.topk(probs_all, k=min(256, probs_all.shape[-1]), dim=-1)
                            top_ids = idxs.tolist()
                            top_ps = vals.tolist()
                        for pos_idx, (d_pre, d_gold, pref_bytes) in enumerate(zip(d_pre_list, d_sub, pref_list)):
                            split_pos_set.add(int(d_pre))
                            d_ids_sp, d_ps_sp = prefix_teacher.prefix_posterior_sparse(
                                top_ids, top_ps, prefix_bytes=pref_bytes, fallback_donor_id=None
                            )
                            is_j1 = (pos_idx == 0)
                            k_pref = "j1" if is_j1 else "j2"
                            audit[f"{k_pref}_total"] += 1
                            if d_ids_sp:
                                audit[f"{k_pref}_soft"] += 1
                                # Measure exact pre-normalized mass & entropy of Q_D
                                plen = len(pref_bytes)
                                raw_m = 0.0
                                for b_id, bp in zip(top_ids, top_ps):
                                    surf = prefix_teacher.base_bytes.get(int(b_id), b"")
                                    if len(surf) > plen and surf.startswith(pref_bytes):
                                        raw_m += bp
                                audit[f"{k_pref}_mass_sum"] += raw_m
                                ent = -sum(p * math.log(max(1e-12, p)) for p in d_ps_sp)
                                audit[f"{k_pref}_ent_sum"] += ent

                                q_dense = torch.zeros(prefix_teacher.donor_vocab_size, dtype=torch.float32, device=device)
                                q_dense[torch.tensor(d_ids_sp, dtype=torch.long, device=device)] = torch.tensor(
                                    d_ps_sp, dtype=torch.float32, device=device
                                )
                                stud_rows.append(z_stud[d_pre])
                                targ_rows.append(q_dense)
                            else:
                                # STRICTLY SKIPPED — zero one-hot fallback!
                                audit[f"{k_pref}_fallback"] += 1
                    else:
                        # matched_split_hard_ce: 1-hot observed donor target on exact same split positions S!
                        for d_pre, d_gold in zip(d_pre_list, d_sub):
                            split_pos_set.add(int(d_pre))
                            stud_rows.append(z_stud[d_pre])
                            hard_gold_ids.append(int(d_gold))

                if stud_rows:
                    if mode == "strict_soft_nofallback":
                        l_sp, _ = prefix_posterior_kl_loss(
                            torch.stack(stud_rows, dim=0),
                            torch.stack(targ_rows, dim=0),
                        )
                    else:
                        l_sp = F.cross_entropy(
                            torch.stack(stud_rows, dim=0),
                            torch.tensor(hard_gold_ids, dtype=torch.long, device=device),
                        )
                    seq_total = seq_total + (1.0 / float(n_seqs)) * l_sp
                    sp_vals.append(float(l_sp.detach().item()))

            # Identical full-vocab L_sync on non-split boundaries for BOTH arms
            sync_pairs = [
                (bp, dp) for (bp, dp) in aln.all_sync_pairs
                if dp not in split_pos_set and bp < z_base.shape[0] and dp < z_stud.shape[0]
            ]
            if sync_pairs:
                bp_t = torch.tensor([p[0] for p in sync_pairs], dtype=torch.long, device=device)
                dp_t = torch.tensor([p[1] for p in sync_pairs], dtype=torch.long, device=device)
                l_sync, m_sync = full_vocab_projected_kl_loss(
                    teacher_base_logits=z_base[bp_t],
                    student_donor_logits=z_stud[dp_t],
                    base_to_first_donor=b2d,
                    topk=256,
                    temperature=1.0,
                )
                seq_total = seq_total + (1.0 / float(n_seqs)) * l_sync
                sync_vals.append(m_sync["proj_kl"])

            if seq_total.requires_grad:
                batch_total = batch_total + seq_total
                has_grad = True

        if has_grad:
            batch_total.backward()
            params = [p for p in student_model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

        if step == 1 or step % max(1, n_steps // 8) == 0 or step == n_steps:
            sp_m = float(sum(sp_vals) / len(sp_vals)) if sp_vals else 0.0
            sy_m = float(sum(sync_vals) / len(sync_vals)) if sync_vals else 0.0
            hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), "sp_loss": round(sp_m, 4), "sync_kl": round(sy_m, 4)})
            print(f"  [P2-A {mode:24s} {step:4d}/{n_steps}] sp={sp_m:.3f} sync={sy_m:.3f} ({time.time()-t0:.0f}s)", flush=True)

    _set_grad_ckpt(student_model, False)
    del opt
    torch.cuda.empty_cache()

    audit_summary = {}
    if mode == "strict_soft_nofallback":
        for k in ("j1", "j2"):
            tot = max(1, audit[f"{k}_total"])
            soft = max(1, audit[f"{k}_soft"])
            audit_summary[k] = {
                "total_positions": audit[f"{k}_total"],
                "soft_used": audit[f"{k}_soft"],
                "fallback_empty": audit[f"{k}_fallback"],
                "soft_pct": round(100.0 * audit[f"{k}_soft"] / tot, 3),
                "fallback_pct": round(100.0 * audit[f"{k}_fallback"] / tot, 3),
                "mean_raw_mass_when_soft": round(audit[f"{k}_mass_sum"] / soft, 4),
                "mean_entropy_nats_when_soft": round(audit[f"{k}_ent_sum"] / soft, 4),
            }
        tot_all = max(1, audit["j1_total"] + audit["j2_total"])
        fb_all = audit["j1_fallback"] + audit["j2_fallback"]
        audit_summary["overall"] = {
            "total_positions": audit["j1_total"] + audit["j2_total"],
            "fallback_empty": fb_all,
            "fallback_pct": round(100.0 * fb_all / tot_all, 3),
            "soft_pct": round(100.0 * (tot_all - fb_all) / tot_all, 3),
        }
        print(f"  [P2-A Fallback Audit] {json.dumps(audit_summary)}", flush=True)

    return {"train_sec": round(time.time() - t0, 1), "history": hist, "fallback_audit": audit_summary}


def main() -> None:
    p = argparse.ArgumentParser(description="Astra P2-A: Soft Strict-Extension Posterior vs Hard Fallback Ablation")
    p.add_argument("--base-model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--donor-tokenizer", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--s2-steps", type=int, default=1600)
    p.add_argument("--batch-seqs", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=384)
    p.add_argument("--cal-docs", type=int, default=10000)
    p.add_argument("--stage2-lr", type=float, default=2e-5)
    p.add_argument("--top-k-layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-bs", type=int, default=64)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"meta": vars(args), "arms": {}}

    base_id = resolve_hf_model(args.base_model)
    donor_id = resolve_hf_model(args.donor_tokenizer)
    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(tok_base, tok_donor, max_subtokens=12)
    new_set = set(new_ids)
    digit_ids_donor = _get_donor_digit_ids(tok_donor)

    _probe_t = tok_base.encode("Hello", add_special_tokens=True)
    _probe_f = tok_base.encode("Hello", add_special_tokens=False)
    base_has_bos = bool(
        tok_base.bos_token_id is not None
        and tok_base.bos_token_id != tok_base.eos_token_id
        and len(_probe_t) > len(_probe_f)
        and _probe_t[0] == tok_base.bos_token_id
    )
    donor_bos_slot = (
        int(tok_donor.bos_token_id)
        if (base_has_bos and tok_donor.bos_token_id is not None)
        else next((int(d) for d, b in shared_d2b.items() if base_has_bos and b == int(tok_base.bos_token_id)), None)
    )
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None
    eval_prepend_bos = donor_bos_slot if (base_has_bos and tok_donor.bos_token_id is None) else None
    eval_add_sp = base_has_bos and (tok_donor.bos_token_id is not None)

    donor_surf_to_id: Dict[bytes, int] = {}
    for d_tid, d_b in donor_bytes.items():
        if d_b and d_b not in donor_surf_to_id:
            donor_surf_to_id[d_b] = int(d_tid)

    def _first_donor_id(rem: bytes) -> Optional[int]:
        if rem in donor_surf_to_id:
            return donor_surf_to_id[rem]
        try:
            ids = tok_donor.encode(rem.decode("utf-8"), add_special_tokens=False)
            if ids:
                return int(ids[0])
        except UnicodeDecodeError:
            pass
        return donor_surf_to_id.get(rem[:1])

    prefix_teacher = PrefixTrieTeacher(base_bytes, _first_donor_id, len(tok_donor))
    cal_texts = load_multilingual_corpus("english", n_docs=args.cal_docs, seed=args.seed, math_ratio=0.0)
    aligned_pool: List[ByteAlignmentResult] = []
    for txt in cal_texts:
        b_ids = tok_base.encode(txt, add_special_tokens=base_has_bos)[: args.seq_len]
        d_raw = tok_donor.encode(txt, add_special_tokens=False)
        d_ids = ([donor_bos_slot] + d_raw)[: args.seq_len] if (base_has_bos and donor_bos_slot is not None) else d_raw[: args.seq_len]
        if len(d_ids) < 16:
            continue
        aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
        if aln.split_targets:
            aligned_pool.append(aln)
    print(f"[P2-A] Aligned {len(aligned_pool)} zero-math prose split docs.", flush=True)

    teacher_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    teacher_model.eval()
    for prm in teacher_model.parameters():
        prm.requires_grad_(False)

    b2d_map = build_base_to_first_donor_map(
        base_vocab_size=teacher_model.get_output_embeddings().weight.shape[0],
        base_bytes=base_bytes,
        shared_donor_to_base=shared_d2b,
        donor_encode_first_id=_first_donor_id,
        donor_vocab_size=len(tok_donor),
        device=device,
    )

    c1_suites = build_diagnostic_suites(
        teacher_model=teacher_model,
        tok_base=tok_base,
        tok_donor=tok_donor,
        prefix_teacher=prefix_teacher,
        digit_ids_donor=digit_ids_donor,
        base_has_bos=base_has_bos,
        donor_bos_slot=donor_bos_slot,
        device=device,
        n_items=200,
    )
    gsm_items = load_gsm8k_eval(0)  # full 1,319

    for mode in ("strict_soft_nofallback", "matched_split_hard_ce"):
        if mode in results["arms"]:
            print(f"[P2-A] Skipping {mode} (already saved).", flush=True)
            continue
        print("=" * 80, flush=True)
        print(f"[P2-A] Running controlled arm: {mode}", flush=True)
        print("=" * 80, flush=True)
        torch.manual_seed(args.seed)
        cfg = LoopAlignConfig(
            stage2_lr=args.stage2_lr,
            stage2_unfreeze_top_k_layers=args.top_k_layers,
            stage2_unfreeze_embeddings=True,
            stage2_split_kl_weight=1.0,
            stage2_sync_kl_weight=1.0,
            stage2_use_shared_sync_kl=False,
            stage2_ce_weight=0.0,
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
        student_model = trainer.install_materialized_tables(copy.deepcopy(teacher_model))
        tr_meta = _train_controlled_prefix_arm(
            mode=mode,
            teacher_model=teacher_model,
            student_model=student_model,
            trainer=trainer,
            aligned_pool=aligned_pool,
            prefix_teacher=prefix_teacher,
            b2d_map=b2d_map,
            n_steps=args.s2_steps,
            batch_seqs=args.batch_seqs,
            seed=args.seed,
            device=device,
        )
        # Offload teacher to CPU during full 22,930-item + C1 eval for max speed & zero OOM
        teacher_model.to("cpu")
        del trainer
        torch.cuda.empty_cache()
        student_model.to(dtype=dtype)

        c1_res = probe_model(
            model=student_model,
            tok_donor=tok_donor,
            suites=c1_suites,
            digit_ids_donor=digit_ids_donor,
            base_has_bos=base_has_bos,
            donor_bos_slot=donor_bos_slot,
            donor_eos_only=donor_eos_only,
            device=device,
            batch_size=args.eval_bs,
        )
        post_g = evaluate_gsm8k(
            student_model, tok_donor, gsm_items, device,
            tracked_token_set=new_set, batch_size=args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos,
            override_eos_ids=donor_eos_only,
        )
        post_ex = run_extra_acl_suite(
            student_model, tok_donor, device,
            "hotpotqa,mmlu,humaneval", n_items=0, batch_size=args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos,
            override_eos_ids=donor_eos_only,
        )
        avg4 = (post_g["acc_pct"] + post_ex["hotpotqa"]["em_pct"] + post_ex["mmlu"]["acc_pct"] + post_ex["humaneval"]["pass1_pct"]) / 4.0
        print(
            f"[P2-A DONE {mode}] GSM8K={post_g['acc_pct']}% (strict {post_g['strict_hash_pct']}%) | "
            f"extra={_summarize_extra(post_ex)} | Avg={avg4:.2f}% | "
            f"C1_GSM_PD={c1_res['gsm8k_gold_split']['mid_all']['p_digit_mean_pct']}% "
            f"C1_KL={c1_res['gsm8k_gold_split']['mid_all'].get('prefix_kl_mean')} "
            f"C1_ArithGrdy={c1_res['arith_3digit']['greedy']['greedy_exact_pct']}%",
            flush=True,
        )
        results["arms"][mode] = {
            **tr_meta,
            "post_stage2_gsm8k": post_g,
            "post_stage2_extra": post_ex,
            "c1_probe": c1_res,
        }
        save_json_atomic(out_path, results)

        del student_model
        gc.collect()
        torch.cuda.empty_cache()
        teacher_model.to(device)

    print("[P2-A ALL COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
