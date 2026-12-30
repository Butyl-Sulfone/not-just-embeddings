#!/usr/bin/env python3
"""LOOP-Align v2 Unified GPU Experiment Suite (Ready for Paper #2 Main Tables).

Three clean, unified, end-to-end two-stage experimental protocols:
  1. z31c_two_stage (Llama-3.2-3B-Instruct, zero-oracle Z31C full E_in+W_U wipe):
       Tests our complete Anti-Compensation Two-Stage pipeline:
         Stage 1: 100% frozen backbone + 1-hop Fast-Order Composer (5.0M tok)
         Stage 2: Materialize + unfreeze ONLY top-K layers & E_in/W_U (+1.5M tok,
                  anchored via KL to frozen native backbone so no forgetting!)
       Arms: two_stage | stage1_only | unordered_two_stage | unfrozen_cpt
  2. coarser_two_stage (Qwen2.5-7B-Instruct -> Llama-3.1Tok, or any coarser pair):
       Replaces v1's pointwise Huber regression with v2's Closed-Loop Full-Vocab
       Donor Stage 1 + Byte-Consistent Top-K Stage 2 polishing!
       Arms: two_stage | stage1_only | unordered_two_stage | unfrozen_cpt
  3. finer_split_v2 (Llama-3.1-8B-Instruct -> Qwen2.5Tok, or any finer pair):
       Tests Pure Byte-Consistent Teacher Distillation (stage2_ce_weight=0.0,
       split byte-prefix posterior KL + vectorized full-vocab teacher projection
       KL) vs. Hybrid vs. Standard Hard-CE on BOTH prose-only (0% math!) and
       mixed calibration streams.
       Arms: pure_distill | hybrid_distill | ce

All arms save per-item hits atomically for exact paired McNemar & 10k bootstrap CI.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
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
    InterfaceConfig,
    LoopAlignConfig,
    LoopAlignTrainer,
    OrderSensitiveComposer,
    PrefixTrieTeacher,
    UnorderedComposer,
    align_base_and_donor_tokens,
    build_base_to_first_donor_map,
    build_digit_orthonormal_basis,
    build_token_byte_table,
    compute_subspace_energy,
)
from loop_align.composer import pack_subtoken_table
from loop_align.baselines import (
    focus_initialize_rows,
    inject_lora_adapters,
    merge_lora_adapters,
    omp_initialize_rows,
    uld_sorted_wasserstein_loss,
)
from loop_align.losses import feedback_kl_and_state_loss
from experiments.acl_benchmarks import run_extra_acl_suite
from experiments.pilot_01_fullswap_and_split import (
    build_vocab_mapping,
    evaluate_gsm8k,
    evaluate_unseen_3digit_arith,
    load_decontaminated_corpus,
    load_gsm8k_eval,
    load_multilingual_corpus,
    resolve_hf_model,
    save_json_atomic,
)


def _summarize_extra(ev_ex: Dict) -> Dict:
    out = {}
    for k, v in (ev_ex or {}).items():
        if not isinstance(v, dict):
            continue
        if "cf1_pct" in v:
            out[k] = f"EM={v.get('em_pct')}/CF1={v.get('cf1_pct')}"
        else:
            out[k] = v.get("acc_pct", v.get("em_pct", v.get("pass1_pct")))
    return out


def _parse_milestones(spec: str) -> set:
    if not spec:
        return set()
    return {int(x.strip()) for x in spec.split(",") if x.strip()}


def make_cosine_scheduler(opt: torch.optim.Optimizer, total_steps: int, min_ratio: float = 0.05):
    warmup = max(5, int(0.05 * total_steps))

    def _lr(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, total_steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr)


def _enable_fp32_student_if_headroom(student: nn.Module, device: torch.device, full_backbone: bool = False) -> bool:
    """Use FP32 master weights + grad checkpointing on >=70GB GPUs when optimizer fits cleanly."""
    n_params = sum(p.numel() for p in student.parameters())
    if full_backbone and n_params > 4_500_000_000:
        return False
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 70 * (1024 ** 3):
        student.float()
        return True
    return False


def _set_grad_ckpt(model: nn.Module, enabled: bool) -> None:
    if enabled and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif not enabled and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()


def _batched_donor_ce_backward(model: nn.Module, valid_batch: List[ByteAlignmentResult], device: torch.device) -> float:
    """Right-padded micro-batched forward+backward donor CE (bit-exact parity, OOM-proof at batch=8 seq=512!)."""
    if not valid_batch:
        return 0.0
    bs = len(valid_batch)
    max_t_all = max(len(a.donor_ids) for a in valid_batch)
    micro_bs = min(4, bs) if (bs > 4 or max_t_all > 400) else bs
    total_val = 0.0
    for start in range(0, bs, micro_bs):
        chunk = valid_batch[start : start + micro_bs]
        c_n = len(chunk)
        max_t = max(len(a.donor_ids) for a in chunk)
        ids = torch.zeros((c_n, max_t), dtype=torch.long, device=device)
        mask = torch.zeros((c_n, max_t), dtype=torch.long, device=device)
        for bi, aln in enumerate(chunk):
            l = len(aln.donor_ids)
            ids[bi, :l] = torch.tensor(aln.donor_ids, dtype=torch.long, device=device)
            mask[bi, :l] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        for bi, aln in enumerate(chunk):
            l = len(aln.donor_ids)
            loss_acc = loss_acc + F.cross_entropy(lg[bi, : l - 1].float(), ids[bi, 1:l]) / float(bs)
        loss_acc.backward()
        total_val += float(loss_acc.detach().item())
        del lg, loss_acc
    return total_val


# =============================================================================
# MODE 1: Z31C TWO-STAGE (Llama-3.2-3B-Instruct, Zero-Oracle Full Swap)
# =============================================================================
def run_z31c_two_stage(args, device: torch.device, results: Dict, out_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (not args.force_rerun) and (args.arm in results.get("z31c_two_stage", {})):
        print(f"  [SKIP] z31c_two_stage arm='{args.arm}' already saved in {out_path.name}.", flush=True)
        return

    model_id = resolve_hf_model(args.base_model or "meta-llama/Llama-3.2-3B-Instruct")
    print("=" * 80, flush=True)
    print(f"[LOOP-Align v2 | z31c_two_stage] Model={model_id} | Arm={args.arm}", flush=True)
    print("=" * 80, flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)

    E_orig = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    W_orig = mod.get_output_embeddings().weight.detach().float().cpu().clone()
    Vb, d_model = E_orig.shape
    Vlim = min(Vb, len(tok))
    tok_bytes = build_token_byte_table(tok, vocab_size=Vlim)

    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := tok_bytes[tid].decode("utf-8", errors="ignore")) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    num_set = set(num_ids)
    sd_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = build_digit_orthonormal_basis(E_orig[sd_ids]).to(device)

    rng_ho = random.Random(2028)
    heldout_3dig = sorted(rng_ho.sample([str(n) for n in range(100, 1000)], 200))
    heldout_set = set(heldout_3dig)
    unseen_num_ids = {tid for tid in num_ids if tok_bytes[tid].decode("ascii") in heldout_set}
    unseen_slots = [i for i, tid in enumerate(num_ids) if tid in unseen_num_ids]
    seen_slots = [i for i, tid in enumerate(num_ids) if tid not in unseen_num_ids]

    E_exact_audit = E_orig[num_ids].to(device)
    W_exact_audit = W_orig[num_ids].to(device)

    gsm_items = load_gsm8k_eval(32 if args.smoke else args.eval_n)
    if "z31c_native_gsm8k" not in results:
        nat_g = evaluate_gsm8k(mod, tok, gsm_items, device, tracked_token_set=num_set, unseen_token_set=unseen_num_ids, batch_size=args.eval_bs)
        nat_3 = evaluate_unseen_3digit_arith(mod, tok, heldout_3dig, device, tracked_token_set=unseen_num_ids, batch_size=args.eval_bs)
        results["z31c_native_gsm8k"] = nat_g
        results["z31c_native_unseen3d"] = nat_3
        if args.eval_extra:
            results["z31c_native_extra"] = run_extra_acl_suite(mod, tok, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs)
        save_json_atomic(out_path, results)
        print(f"  [Native] GSM8K={nat_g['acc_pct']}% | Unseen3D={nat_3['unseen_3dig_acc_pct']}% | extra={ {k: v.get('acc_pct', v.get('em_pct', v.get('pass1_pct'))) for k, v in results.get('z31c_native_extra', {}).items()} }", flush=True)

    # Zero-oracle wipe of ALL 1,100 numeric rows in BOTH E_in and W_U
    in_emb = nn.Embedding(Vb, d_model, device=device, dtype=dtype)
    out_head = nn.Linear(d_model, Vb, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        in_emb.weight.copy_(E_orig.to(device=device, dtype=dtype))
        out_head.weight.copy_(W_orig.to(device=device, dtype=dtype))
        in_emb.weight[num_ids] = 0.0
        out_head.weight[num_ids] = 0.0
    mod.set_input_embeddings(in_emb)
    mod.set_output_embeddings(out_head)
    if hasattr(mod, "config") and hasattr(mod.config, "tie_word_embeddings"):
        mod.config.tie_word_embeddings = False

    E_base_f32 = in_emb.weight.detach().float().clone()
    W_base_f32 = out_head.weight.detach().float().clone()
    assert float(E_base_f32[num_ids].abs().max().item()) == 0.0
    assert float(W_base_f32[num_ids].abs().max().item()) == 0.0

    sh_ids = [tid for tid in range(Vlim) if tid not in num_set and tok_bytes[tid]]
    sh_t = torch.tensor(sh_ids[:8192], dtype=torch.long, device=device)
    med_ein_norm = float(E_base_f32[sh_t].norm(dim=-1).median().item())

    digit_sub_lists = [[sd_ids[int(ch)] for ch in tok_bytes[tid].decode("ascii")] for tid in num_ids]
    sub_ids, sub_lens = pack_subtoken_table(digit_sub_lists, max_subtokens=4, pad_id=0, device=device)
    num_tid_t = torch.tensor(num_ids, dtype=torch.long, device=device)

    # Build clean 0%-unseen chunks
    n_docs = 400 if args.smoke else max(args.cal_docs, 22000)
    cal_texts = load_decontaminated_corpus(n_docs=n_docs, seed=args.seed, math_ratio=0.70, exclude_substrings=heldout_3dig)
    chunks: List[List[int]] = []
    buf: List[int] = []
    eos_tok = tok.eos_token_id if tok.eos_token_id is not None else 0
    for txt in cal_texts:
        ids = tok.encode(txt, add_special_tokens=False)
        if any(t in unseen_num_ids for t in ids):
            continue
        buf.extend(ids + [eos_tok])
        while len(buf) >= args.seq_len + 1:
            ch = buf[: args.seq_len + 1]
            buf = buf[args.seq_len + 1 :]
            chunks.append(ch)
    random.Random(args.seed).shuffle(chunks)
    print(f"  Built {len(chunks)} clean chunks (~{len(chunks)*args.seq_len/1e6:.2f}M tok, 0% unseen overlap).", flush=True)

    is_num_mask = torch.zeros(Vb, dtype=torch.bool, device=device)
    tid_to_slot = torch.zeros(Vb, dtype=torch.long, device=device)
    for slot, tid in enumerate(num_ids):
        is_num_mask[tid] = True
        tid_to_slot[tid] = slot

    @torch.no_grad()
    def _eval_model(tag: str, model_eval: nn.Module, tok_seen: int, elapsed_s: float) -> Dict:
        e_rows = model_eval.get_input_embeddings().weight[num_tid_t].detach().float()
        w_rows = model_eval.get_output_embeddings().weight[num_tid_t].detach().float()
        ev_g = evaluate_gsm8k(model_eval, tok, gsm_items, device, tracked_token_set=num_set, unseen_token_set=unseen_num_ids, batch_size=args.eval_bs)
        ev_3 = evaluate_unseen_3digit_arith(model_eval, tok, heldout_3dig, device, tracked_token_set=unseen_num_ids, batch_size=args.eval_bs)
        e_dig = compute_subspace_energy(e_rows, U_digit)
        ce_s = float(F.cosine_similarity(e_rows[seen_slots], E_exact_audit[seen_slots], dim=-1).mean().item())
        ce_u = float(F.cosine_similarity(e_rows[unseen_slots], E_exact_audit[unseen_slots], dim=-1).mean().item())
        cw_s = float(F.cosine_similarity(w_rows[seen_slots], W_exact_audit[seen_slots], dim=-1).mean().item())
        cw_u = float(F.cosine_similarity(w_rows[unseen_slots], W_exact_audit[unseen_slots], dim=-1).mean().item())
        wu_r = float((w_rows.norm(dim=-1) / max(1e-8, med_ein_norm)).max().item())
        rec = {
            "tag": tag, "tokens_seen": tok_seen, "elapsed_sec": round(elapsed_s, 1),
            "gsm8k": ev_g, "unseen_3dig": ev_3, "E_dig": round(e_dig, 5),
            "ein_cos_seen": round(ce_s, 4), "ein_cos_unseen": round(ce_u, 4),
            "wu_cos_seen": round(cw_s, 4), "wu_cos_unseen": round(cw_u, 4),
            "wu_max_norm_ratio": round(wu_r, 3),
        }
        print(
            f"  [Z31C-v2 {args.arm:18s} | {tag:8s} | {tok_seen/1e6:4.2f}M] "
            f"GSM8K={ev_g['acc_pct']:5.1f}% (strict {ev_g['strict_hash_pct']:4.1f}%) | "
            f"Unseen3D={ev_3['unseen_3dig_acc_pct']:5.1f}% | emit={ev_g['token_emission_pct']:.2f}% | "
            f"E_dig={e_dig:.4f} | cosE={ce_s:.3f}/{ce_u:.3f} cosW={cw_s:.3f}/{cw_u:.3f} | WUmax={wu_r:.2f}x | {elapsed_s:.0f}s",
            flush=True,
        )
        return rec

    history: List[Dict] = []
    t0 = time.time()
    bsz = args.batch_seqs
    s1_steps = 40 if args.smoke else args.s1_steps
    s2_steps = 20 if args.smoke else args.s2_steps
    chunk_ptr = 0
    tokens_seen = 0

    if args.arm in ("unfrozen_cpt", "focus_cpt", "omp_cpt"):
        # Matched-budget standard full-model CPT from FVT piece-mean, FOCUS sparsemax, or TokenSurgeon OMP-16 init!
        with torch.no_grad():
            if args.arm in ("focus_cpt", "omp_cpt"):
                sh_non_num = torch.tensor(
                    [i for i in range(Vb) if i not in num_set], dtype=torch.long, device=device
                )
                if args.arm == "focus_cpt":
                    init_e, init_w = focus_initialize_rows(
                        E_base_f32, W_base_f32, sh_non_num, sub_ids, sub_lens, topk=64, temperature=0.05
                    )
                else:
                    init_e, init_w = omp_initialize_rows(
                        E_base_f32, W_base_f32, sh_non_num, sub_ids, sub_lens, n_anchors=16
                    )
                in_emb.weight[num_tid_t] = init_e.to(dtype=dtype)
                out_head.weight[num_tid_t] = init_e.to(dtype=dtype) if mod.config.tie_word_embeddings else init_w.to(dtype=dtype)
            else:
                sub_e = F.embedding(sub_ids, E_base_f32)
                pos_m = (torch.arange(sub_ids.shape[1], device=device).unsqueeze(0) < sub_lens.unsqueeze(1)).unsqueeze(-1).float()
                init_r = (sub_e * pos_m).sum(1) / sub_lens.unsqueeze(1).float()
                init_r = init_r * (med_ein_norm / init_r.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                in_emb.weight[num_tid_t] = init_r.to(dtype=dtype)
                out_head.weight[num_tid_t] = init_r.to(dtype=dtype)
        use_fp32 = _enable_fp32_student_if_headroom(mod, device)
        history.append(_eval_model("step0", mod, 0, 0.0))
        _set_grad_ckpt(mod, use_fp32)
        for p in mod.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(mod.parameters(), lr=args.stage2_lr, weight_decay=0.01, foreach=False)
        tot_steps = s1_steps + s2_steps
        sched = make_cosine_scheduler(opt, tot_steps)
        mod.train()
        for step in range(1, tot_steps + 1):
            batch_chs = [chunks[(chunk_ptr + j) % len(chunks)] for j in range(bsz)]
            chunk_ptr += bsz
            tok_t = torch.tensor(batch_chs, dtype=torch.long, device=device)
            tokens_seen += int(tok_t[:, :-1].numel())
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = mod(input_ids=tok_t[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(lg.float().reshape(-1, Vb), tok_t[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()
            if step in (s1_steps, tot_steps):
                _set_grad_ckpt(mod, False)
                rec_c = _eval_model(f"cpt_s{step}", mod, tokens_seen, time.time() - t0)
                if step == tot_steps and args.eval_extra:
                    rec_c["extra"] = run_extra_acl_suite(mod, tok, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs)
                    print(f"    [{args.arm} Extra] { {k: v.get('acc_pct', v.get('em_pct', v.get('pass1_pct'))) for k, v in rec_c['extra'].items()} }", flush=True)
                history.append(rec_c)
                _set_grad_ckpt(mod, use_fp32)
                mod.train()
    elif args.arm == "tokalign":
        # TokAlign (Li et al., ACL 2025) Two-Stage SOTA:
        #   Stage 1: 100% frozen backbone, train per-row FP32 new embeddings (standard CE)
        #   Stage 2: Unfreeze full backbone + embeddings for matched-budget CPT
        with torch.no_grad():
            sub_e = F.embedding(sub_ids, E_base_f32)
            pos_m = (torch.arange(sub_ids.shape[1], device=device).unsqueeze(0) < sub_lens.unsqueeze(1)).unsqueeze(-1).float()
            init_r = (sub_e * pos_m).sum(1) / sub_lens.unsqueeze(1).float()
            init_r = init_r * (med_ein_norm / init_r.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            in_emb.weight[num_tid_t] = init_r.to(dtype=dtype)
            out_head.weight[num_tid_t] = init_r.to(dtype=dtype)
        history.append(_eval_model("step0", mod, 0, 0.0))

        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        rows_param = nn.Parameter(init_r.clone().float())
        opt1 = torch.optim.AdamW([rows_param], lr=args.lr, weight_decay=1e-2)
        sched1 = make_cosine_scheduler(opt1, s1_steps)
        for step in range(1, s1_steps + 1):
            batch_chs = [chunks[(chunk_ptr + j) % len(chunks)] for j in range(bsz)]
            chunk_ptr += bsz
            tok_t = torch.tensor(batch_chs, dtype=torch.long, device=device)
            inp_ids, tgt_ids = tok_t[:, :-1], tok_t[:, 1:]
            tokens_seen += int(inp_ids.numel())
            opt1.zero_grad(set_to_none=True)
            flat_in = inp_ids.reshape(-1)
            m_in = is_num_mask[flat_in]
            emb_flat = F.embedding(flat_in, E_base_f32)
            if m_in.any():
                emb_flat = emb_flat.clone()
                emb_flat[m_in] = rows_param[tid_to_slot[flat_in[m_in]]]
            inputs_embeds = emb_flat.view(bsz, args.seq_len, d_model).to(dtype=dtype)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_last = mod.model(inputs_embeds=inputs_embeds, use_cache=False).last_hidden_state
            W_full = W_base_f32.clone()
            W_full[num_tid_t] = rows_param
            logits = F.linear(h_last.float(), W_full)
            loss = F.cross_entropy(logits.view(-1, Vb), tgt_ids.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([rows_param], 1.0)
            opt1.step()
            sched1.step()
            if step == s1_steps:
                with torch.no_grad():
                    in_emb.weight[num_tid_t] = rows_param.detach().to(dtype=dtype)
                    out_head.weight[num_tid_t] = rows_param.detach().to(dtype=dtype)
                history.append(_eval_model("stage1", mod, tokens_seen, time.time() - t0))

        # Stage 2: Full-model CPT for s2_steps
        use_fp32 = _enable_fp32_student_if_headroom(mod, device)
        _set_grad_ckpt(mod, use_fp32)
        for p in mod.parameters():
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(mod.parameters(), lr=args.stage2_lr, weight_decay=0.01, foreach=False)
        sched2 = make_cosine_scheduler(opt2, s2_steps)
        mod.train()
        for step in range(1, s2_steps + 1):
            batch_chs = [chunks[(chunk_ptr + j) % len(chunks)] for j in range(bsz)]
            chunk_ptr += bsz
            tok_t = torch.tensor(batch_chs, dtype=torch.long, device=device)
            tokens_seen += int(tok_t[:, :-1].numel())
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = mod(input_ids=tok_t[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(lg.float().reshape(-1, Vb), tok_t[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt2.step()
            sched2.step()
        _set_grad_ckpt(mod, False)
        rec_t2 = _eval_model("stage2", mod, tokens_seen, time.time() - t0)
        if args.eval_extra:
            rec_t2["extra"] = run_extra_acl_suite(mod, tok, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs)
            print(f"    [TokAlign Stage2 Extra] { {k: v.get('acc_pct', v.get('em_pct', v.get('pass1_pct'))) for k, v in rec_t2['extra'].items()} }", flush=True)
        history.append(rec_t2)
    else:
        # ------------------------------------------------------------------
        # STAGE 1: Unified LOOP-Align Frozen-Backbone Synthesis
        #          OrderSensitiveComposer + zero-init FP32 per_row_residual!
        # ------------------------------------------------------------------
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

        cls = UnorderedComposer if args.arm == "unordered_two_stage" else OrderSensitiveComposer
        comp_cfg = InterfaceConfig(
            d_model=d_model, d_hidden=args.d_hidden, n_heads=8, n_layers=2,
            max_subtokens=4, target_ref_norm=med_ein_norm, exact_norm_match=True,
        )
        composer = cls(comp_cfg).to(device)
        res_param: Optional[nn.Parameter] = None
        opt1_groups = [{"params": list(composer.parameters()), "lr": args.lr, "weight_decay": 1e-2}]
        if not args.no_residual:
            res_param = nn.Parameter(torch.zeros((len(num_ids), d_model), dtype=torch.float32, device=device))
            opt1_groups.append({"params": [res_param], "lr": args.lr * 3.0, "weight_decay": 0.05})
        s1_params = list(composer.parameters()) + ([res_param] if res_param is not None else [])
        opt1 = torch.optim.AdamW(opt1_groups)
        sched1 = make_cosine_scheduler(opt1, s1_steps)

        def _compose_z31c_rows(materialize: bool = False) -> torch.Tensor:
            base_r = (
                composer.materialize(E_base_f32, sub_ids, sub_lens)
                if materialize
                else composer(E_base_f32, sub_ids, sub_lens)
            )
            if res_param is None:
                return base_r
            out_r = base_r + res_param
            return out_r * (med_ein_norm / out_r.norm(dim=-1, keepdim=True).clamp_min(1e-8))

        # Evaluate step 0
        with torch.no_grad():
            r0 = _compose_z31c_rows(materialize=True)
            in_emb.weight[num_tid_t] = r0.to(dtype=dtype)
            out_head.weight[num_tid_t] = r0.to(dtype=dtype)
        history.append(_eval_model("step0", mod, 0, 0.0))

        for step in range(1, s1_steps + 1):
            batch_chs = [chunks[(chunk_ptr + j) % len(chunks)] for j in range(bsz)]
            chunk_ptr += bsz
            tok_t = torch.tensor(batch_chs, dtype=torch.long, device=device)
            inp_ids, tgt_ids = tok_t[:, :-1], tok_t[:, 1:]
            tokens_seen += int(inp_ids.numel())

            opt1.zero_grad(set_to_none=True)
            rows = _compose_z31c_rows(materialize=False)  # Tied E_in == W_U on natively tied Llama-3.2!

            flat_in = inp_ids.reshape(-1)
            m_in = is_num_mask[flat_in]
            emb_flat = F.embedding(flat_in, E_base_f32)
            if m_in.any():
                emb_flat = emb_flat.clone()
                emb_flat[m_in] = rows[tid_to_slot[flat_in[m_in]]]
            inputs_embeds = emb_flat.view(bsz, args.seq_len, d_model).to(dtype=dtype)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_last = mod.model(inputs_embeds=inputs_embeds, use_cache=False).last_hidden_state
            W_full = W_base_f32.clone()
            W_full[num_tid_t] = rows
            logits = F.linear(h_last.float(), W_full)

            flat_tg = tgt_ids.reshape(-1)
            per_tok_ce = F.cross_entropy(logits.view(-1, Vb), flat_tg, reduction="none")
            # Unified LOOP-Align gentle weighting (identical to coarser_two_stage: 2.0 / 1.0!)
            w = 1.0 + 2.0 * is_num_mask[flat_tg].float() + 1.0 * m_in.float()
            loss = (per_tok_ce * w).sum() / w.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
            opt1.step()
            sched1.step()

            if step == s1_steps:
                with torch.no_grad():
                    r_fin = _compose_z31c_rows(materialize=True)
                    in_emb.weight[num_tid_t] = r_fin.to(dtype=dtype)
                    out_head.weight[num_tid_t] = r_fin.to(dtype=dtype)
                history.append(_eval_model("stage1", mod, tokens_seen, time.time() - t0))

        # ------------------------------------------------------------------
        # STAGE 2: Unified Dual-End Interface Polishing (Bottom-4 + Top-2 + New Rows)
        #          with Clean Zero-Number-Prefix Shared-Subspace Native KL Anchor!
        # ------------------------------------------------------------------
        if args.arm != "stage1_only" and s2_steps > 0:
            anchor_mod = copy.deepcopy(mod)
            anchor_mod.eval()
            for p in anchor_mod.parameters():
                p.requires_grad_(False)
            sh_non_num_t = torch.tensor(
                [i for i in range(Vb) if i not in num_set], dtype=torch.long, device=device
            )

            use_fp32 = _enable_fp32_student_if_headroom(mod, device)
            _set_grad_ckpt(mod, use_fp32)
            for p in mod.parameters():
                p.requires_grad_(False)

            emb_p: List[nn.Parameter] = []
            layer_p: List[nn.Parameter] = []
            seen_p = set()
            for mod_e in (mod.get_input_embeddings(), mod.get_output_embeddings()):
                for p in mod_e.parameters():
                    if id(p) not in seen_p:
                        p.requires_grad_(True)
                        emb_p.append(p)
                        seen_p.add(id(p))
            n_l = len(mod.model.layers)
            active_l = set(range(max(0, n_l - args.top_k_layers), n_l))
            if args.bottom_k_layers > 0:
                active_l.update(range(0, min(n_l, args.bottom_k_layers)))
            if args.s2_full_backbone:
                active_l = set(range(n_l))
                if hasattr(mod.model, "norm"):
                    for p in mod.model.norm.parameters():
                        if id(p) not in seen_p:
                            p.requires_grad_(True)
                            layer_p.append(p)
                            seen_p.add(id(p))
            for idx in sorted(active_l):
                for p in mod.model.layers[idx].parameters():
                    if id(p) not in seen_p:
                        p.requires_grad_(True)
                        layer_p.append(p)
                        seen_p.add(id(p))

            trainable = emb_p + layer_p
            # Zero weight_decay on emb_p so gradient-masked native shared rows stay bit-for-bit untouched!
            opt2 = torch.optim.AdamW(
                [
                    {"params": layer_p, "lr": args.stage2_lr, "weight_decay": 0.01},
                    {"params": emb_p, "lr": args.stage2_lr * float(args.s2_emb_lr_mult), "weight_decay": 0.0},
                ],
                foreach=False,
            )
            sched2 = make_cosine_scheduler(opt2, s2_steps)
            mod.train()

            for step in range(1, s2_steps + 1):
                batch_chs = [chunks[(chunk_ptr + j) % len(chunks)] for j in range(bsz)]
                chunk_ptr += bsz
                tok_t = torch.tensor(batch_chs, dtype=torch.long, device=device)
                inp_ids, tgt_ids = tok_t[:, :-1], tok_t[:, 1:]
                tokens_seen += int(inp_ids.numel())

                opt2.zero_grad(set_to_none=True)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        z_anc = anchor_mod(input_ids=inp_ids, use_cache=False).logits.float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_stu = mod(input_ids=inp_ids, use_cache=False).logits.float()

                flat_tg = tgt_ids.reshape(-1)
                per_ce = F.cross_entropy(z_stu.view(-1, Vb), flat_tg, reduction="none")
                is_nt = is_num_mask[flat_tg].float()
                w = 1.0 + 3.0 * is_nt
                l_ce = (per_ce * w).sum() / w.sum().clamp_min(1.0)

                # Clean Zero-Number-Prefix Shared-Subspace KL Anchor:
                # Only positions with ZERO prior multi-digit tokens in inp_ids (where anchor_mod
                # is bit-for-bit identical to Native!) and ONLY over shared non-numeric vocab!
                seen_num_pref = (torch.cumsum(is_num_mask[inp_ids].long(), dim=1) > 0).reshape(-1)
                clean_non_num = (~seen_num_pref) & (~is_num_mask[flat_tg])
                l_kl = torch.zeros((), dtype=torch.float32, device=device)
                if clean_non_num.any() and args.s2_anchor_w > 0.0:
                    za_sh = z_anc.view(-1, Vb)[clean_non_num][:, sh_non_num_t]
                    zs_sh = z_stu.view(-1, Vb)[clean_non_num][:, sh_non_num_t]
                    t_top, top_i = torch.topk(za_sh, k=256, dim=-1)
                    s_top = torch.gather(zs_sh, dim=-1, index=top_i)
                    tp = F.softmax(t_top, dim=-1)
                    l_kl = (tp * (F.log_softmax(t_top, dim=-1) - F.log_softmax(s_top, dim=-1))).sum(-1).mean()

                loss = l_ce + float(args.s2_anchor_w) * l_kl
                loss.backward()
                # Preserve all 127k native embeddings untouched; apply high emb LR ONLY to new numeric rows!
                with torch.no_grad():
                    for p in emb_p:
                        if p.grad is not None and p.shape[0] == Vb:
                            p.grad[~is_num_mask] = 0.0
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt2.step()
                sched2.step()

            _set_grad_ckpt(mod, False)
            del anchor_mod
            torch.cuda.empty_cache()
            rec_s2 = _eval_model("stage2", mod, tokens_seen, time.time() - t0)
            if args.eval_extra:
                rec_s2["extra"] = run_extra_acl_suite(mod, tok, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs)
                print(f"    [Stage2 Extra] { {k: v.get('acc_pct', v.get('em_pct', v.get('pass1_pct'))) for k, v in rec_s2['extra'].items()} }", flush=True)
            history.append(rec_s2)

    results.setdefault("z31c_two_stage", {})[args.arm] = {
        "model": model_id, "arm": args.arm, "s1_steps": s1_steps, "s2_steps": s2_steps,
        "top_k_layers": args.top_k_layers, "tokens_seen": tokens_seen, "history": history,
    }
    save_json_atomic(out_path, results)


# =============================================================================
# MODE 2: COARSER TWO-STAGE (Qwen2.5-7B -> Llama-3.1Tok, Closed-Loop Full Vocab!)
# =============================================================================
def run_coarser_two_stage(args, device: torch.device, results: Dict, out_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm_out_key_chk = args.arm_tag or args.arm
    if (not args.force_rerun) and (arm_out_key_chk in results.get("coarser_two_stage", {})):
        print(f"  [SKIP] coarser_two_stage arm='{arm_out_key_chk}' already saved in {out_path.name}.", flush=True)
        return

    base_id = resolve_hf_model(args.base_model or "Qwen/Qwen2.5-7B-Instruct")
    donor_id = resolve_hf_model(args.donor_tokenizer or "meta-llama/Llama-3.1-8B-Instruct")
    print("=" * 80, flush=True)
    print(f"[LOOP-Align v2 | coarser_two_stage] {base_id} -> {donor_id} | Arm={args.arm}", flush=True)
    print("=" * 80, flush=True)

    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(
        tok_base, tok_donor, max_subtokens=args.max_subtokens
    )
    new_set = set(new_ids)
    _probe_t = tok_base.encode("Hello", add_special_tokens=True)
    _probe_f = tok_base.encode("Hello", add_special_tokens=False)
    base_has_bos = bool(
        tok_base.bos_token_id is not None
        and tok_base.bos_token_id != tok_base.eos_token_id
        and len(_probe_t) > len(_probe_f)
        and _probe_t[0] == tok_base.bos_token_id
    )
    donor_eos_only = [int(tok_donor.eos_token_id)] if tok_donor.eos_token_id is not None else None

    rng_ho = random.Random(2028)
    heldout_3dig = sorted(rng_ho.sample([str(n) for n in range(100, 1000)], 200))
    heldout_set = set(heldout_3dig)
    unseen_donor_ids = {d for d in new_ids if donor_bytes.get(d, b"").decode("utf-8", errors="ignore") in heldout_set}
    num_slots = [
        i for i, d in enumerate(new_ids)
        if (s := donor_bytes.get(d, b"").decode("utf-8", errors="ignore")).isascii() and s.isdigit() and len(s) >= 2
    ]
    num_donor_set = {new_ids[i] for i in num_slots}
    num_slots_t = torch.tensor(num_slots, dtype=torch.long, device=device)

    probe_b = tok_base.encode("the", add_special_tokens=False)
    probe_d = tok_donor.encode("the", add_special_tokens=False)
    is_sp_base = bool(
        probe_b
        and isinstance(tok_base.convert_ids_to_tokens(int(probe_b[0])), str)
        and tok_base.convert_ids_to_tokens(int(probe_b[0])).startswith("\u2581")
    )
    is_sp_donor = bool(
        probe_d
        and isinstance(tok_donor.convert_ids_to_tokens(int(probe_d[0])), str)
        and tok_donor.convert_ids_to_tokens(int(probe_d[0])).startswith("\u2581")
    )

    cal_texts = load_multilingual_corpus(
        args.cal_corpus,
        n_docs=250 if args.smoke else args.cal_docs, seed=args.seed, math_ratio=args.math_ratio, exclude_substrings=heldout_3dig
    )
    aligned_pool: List[ByteAlignmentResult] = []
    for txt in cal_texts:
        txt_b = (" " + txt) if (is_sp_donor and not is_sp_base) else txt
        txt_d = (" " + txt) if (is_sp_base and not is_sp_donor) else txt
        b_ids = tok_base.encode(txt_b, add_special_tokens=base_has_bos)[: args.seq_len]
        if base_has_bos and tok_donor.bos_token_id is not None:
            d_ids = ([int(tok_donor.bos_token_id)] + tok_donor.encode(txt_d, add_special_tokens=False))[: args.seq_len]
        else:
            d_ids = tok_donor.encode(txt_d, add_special_tokens=False)[: args.seq_len]
        if len(d_ids) < 16 or any(t in unseen_donor_ids for t in d_ids):
            continue
        aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
        if aln.feedback_pairs or aln.merge_targets or aln.split_targets:
            aligned_pool.append(aln)
    print(f"  Aligned {len(aligned_pool)} docs (corpus={args.cal_corpus}, joint_mixed={args.joint_mixed}, V_B={len(tok_base)}, V_D={len(tok_donor)}, new={len(new_ids)}, num_slots={len(num_slots)}).", flush=True)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    gsm_items = load_gsm8k_eval(32 if args.smoke else args.eval_n)

    if "coarser_native_gsm8k" not in results:
        nat = evaluate_gsm8k(base_model, tok_base, gsm_items, device, batch_size=args.eval_bs, add_special_tokens=base_has_bos)
        results["coarser_native_gsm8k"] = nat
        if args.eval_extra:
            results["coarser_native_extra"] = run_extra_acl_suite(base_model, tok_base, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos)
        save_json_atomic(out_path, results)
        print(f"  [Native {Path(base_id).name}] GSM8K={nat['acc_pct']}% (strict {nat['strict_hash_pct']}%, n={nat['n']}) | extra={_summarize_extra(results.get('coarser_native_extra', {}))}", flush=True)

    sd_b = [tok_base.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    U_digit = build_digit_orthonormal_basis(base_model.get_input_embeddings().weight[sd_b].detach().float().cpu())

    def _first_donor_id(rem: bytes) -> Optional[int]:
        ids = tok_donor.encode(rem.decode("utf-8", errors="replace"), add_special_tokens=False)
        return int(ids[0]) if ids else None

    prefix_teacher_mixed = PrefixTrieTeacher(base_bytes, _first_donor_id, len(tok_donor)) if args.joint_mixed else None
    b2d_map = build_base_to_first_donor_map(
        base_vocab_size=base_model.get_output_embeddings().weight.shape[0],
        base_bytes=base_bytes,
        shared_donor_to_base=shared_d2b,
        donor_encode_first_id=_first_donor_id,
        donor_vocab_size=len(tok_donor),
        device=device,
    )

    cfg = LoopAlignConfig(
        d_hidden=args.d_hidden, n_heads=8, n_layers=2, max_subtokens=args.max_subtokens,
        composer_type="unordered" if args.arm == "unordered_two_stage" else "order_sensitive",
        use_per_row_residual=(not args.no_residual),
        residual_lr_mult=3.0, residual_weight_decay=0.05,
        stage1_lr=args.lr, feedback_weight=args.fb_weight,
        max_live_wu_slots=4096, closed_loop_new_tgt_weight=2.0, closed_loop_post_new_weight=1.0,
        stage2_lr=args.stage2_lr,
        stage2_unfreeze_top_k_layers=args.top_k_layers,
        stage2_unfreeze_bottom_k_layers=args.bottom_k_layers,
        stage2_full_backbone=args.s2_full_backbone,
        stage2_mask_shared_embeddings=(not args.no_s2_mask_shared),
        stage2_emb_lr_mult=args.s2_emb_lr_mult,
        stage2_split_kl_weight=(1.0 if args.joint_mixed else 0.0),
        stage2_sync_kl_weight=args.s2_anchor_w,
        stage2_use_shared_sync_kl=True,
        stage2_ce_weight=1.0, stage2_ce_new_weight=args.s2_ce_new_w,
        topk_kl=256, use_bf16_backbone=(device.type == "cuda"),
    )
    arm_out_key = args.arm_tag or args.arm
    milestones = _parse_milestones(args.eval_milestones)
    milestone_evals: Dict[str, Dict] = {}
    trainer = LoopAlignTrainer(
        base_model=base_model, donor_vocab_size=len(tok_donor), shared_donor_to_base=shared_d2b,
        new_donor_ids=new_ids, new_donor_subtokens=new_subs, cfg=cfg, device=device, digit_basis_u=U_digit,
    )

    if "coarser_step0_piecemean" not in results:
        st0 = trainer.install_materialized_tables(copy.deepcopy(base_model))
        e0 = evaluate_gsm8k(st0, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        e0_3 = evaluate_unseen_3digit_arith(st0, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        e0_ex = run_extra_acl_suite(st0, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
        del st0
        torch.cuda.empty_cache()
        results["coarser_step0_piecemean"] = {"gsm8k": e0, "unseen_3dig": e0_3, "extra": e0_ex}
        save_json_atomic(out_path, results)
        print(f"  [Step-0 Piece-Mean] GSM8K={e0['acc_pct']}% (emit={e0['token_emission_pct']}%) | Unseen3D={e0_3['unseen_3dig_acc_pct']}% | extra={ {k: v.get('acc_pct', v.get('em_pct', v.get('pass1_pct'))) for k, v in e0_ex.items()} }", flush=True)

    rng = random.Random(args.seed)
    s1_steps = 30 if args.smoke else args.s1_steps
    s2_steps = 20 if args.smoke else args.s2_steps
    t0 = time.time()
    s1_hist: List[Dict] = []
    s2_hist: List[Dict] = []

    if args.arm in ("uld", "shared_kd_ce"):
        # Symmetric cross-tokenizer distillation baselines on Coarser-Merge (exact same 1600-step budget!)
        student = trainer.install_materialized_tables(copy.deepcopy(base_model))
        trainer.release_stage1_memory()
        use_fp32 = _enable_fp32_student_if_headroom(student, device)
        opt_kd = trainer.prepare_stage2_optimizer(student)
        _set_grad_ckpt(student, True)
        tot_steps = s1_steps + s2_steps
        sched_kd = make_cosine_scheduler(opt_kd, tot_steps)
        student.train()
        for step in range(1, tot_steps + 1):
            batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
            opt_kd.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            tot_v, aux_v, ce_v = 0.0, 0.0, 0.0
            for aln in valid:
                b_t = torch.tensor(aln.base_ids, dtype=torch.long, device=device).unsqueeze(0)
                d_t = torch.tensor(aln.donor_ids, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        z_b = base_model(input_ids=b_t, use_cache=False).logits.squeeze(0).float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_s = student(input_ids=d_t, use_cache=False).logits.squeeze(0).float()
                if args.arm == "uld":
                    l_ce = F.cross_entropy(z_s[:-1], d_t[0, 1:])
                    pairs = [(bp, dp) for (bp, dp) in aln.all_sync_pairs if bp < z_b.shape[0] and dp < z_s.shape[0]]
                    if pairs:
                        bp_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
                        dp_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
                        l_aux = uld_sorted_wasserstein_loss(z_b[bp_t], z_s[dp_t], topk=512)
                    else:
                        l_aux = torch.zeros((), dtype=torch.float32, device=device)
                else:
                    # Shared-KD + CE on coarser: shared-vocab KL on sync pairs + standard donor CE
                    l_ce = F.cross_entropy(z_s[:-1], d_t[0, 1:])
                    pairs = [
                        (bp, dp) for (bp, dp) in aln.all_sync_pairs
                        if bp < z_b.shape[0] and dp < z_s.shape[0]
                    ]
                    if pairs and trainer._shared_b_t is not None and trainer._shared_d_t is not None:
                        bp_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
                        dp_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
                        l_aux, _ = feedback_kl_and_state_loss(
                            z_b[bp_t][:, trainer._shared_b_t],
                            z_s[dp_t][:, trainer._shared_d_t],
                            state_weight=0.0, topk_kl=256,
                        )
                    else:
                        l_aux = torch.zeros((), dtype=torch.float32, device=device)
                loss = (l_ce + l_aux) / float(len(valid))
                loss.backward()
                tot_v += float(loss.detach().item())
                aux_v += float(l_aux.detach().item()) / float(len(valid))
                ce_v += float(l_ce.detach().item()) / float(len(valid))
            if valid:
                torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                opt_kd.step()
            sched_kd.step()
            if step == 1 or step % max(1, tot_steps // 6) == 0 or step == tot_steps:
                s1_hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), "total": round(tot_v, 4), "aux": round(aux_v, 4), "ce": round(ce_v, 4)})
                print(f"  [Coarser-{args.arm:12s} {step:4d}/{tot_steps}] total={tot_v:.3f} aux={aux_v:.3f} ce={ce_v:.3f}", flush=True)
        _set_grad_ckpt(student, False)
        del opt_kd, base_model, trainer
        torch.cuda.empty_cache()
        student.to(dtype=dtype)
        ev_fin = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_fin3 = evaluate_unseen_3digit_arith(student, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_fin_ex = run_extra_acl_suite(student, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
        print(f"  [{arm_out_key} Final] GSM8K={ev_fin['acc_pct']}% (strict {ev_fin['strict_hash_pct']}%, emit={ev_fin['token_emission_pct']}%) | Unseen3D={ev_fin3['unseen_3dig_acc_pct']}% | extra={_summarize_extra(ev_fin_ex)}", flush=True)
        results.setdefault("coarser_two_stage", {})[arm_out_key] = {
            "gsm8k": ev_fin, "unseen_3dig": ev_fin3, "extra": ev_fin_ex, "stage1_history": s1_hist,
            "milestones": milestone_evals,
        }
        save_json_atomic(out_path, results)
        return

    if args.arm in ("interface_ce", "lora_ce"):
        # Symmetric Coarser-Merge baselines:
        #   interface_ce: Bottom-4 + Top-2 + new emb rows with pure donor CE (exact mirror of Finer Top-2 Hard-CE)
        #   lora_ce:      All-layer LoRA (r=32, alpha=64) + new emb rows with pure donor CE
        student = trainer.install_materialized_tables(base_model)
        trainer.release_stage1_memory()
        trainer.base_model = None
        del base_model
        torch.cuda.empty_cache()
        tot_steps = s1_steps + s2_steps
        new_id_mask = torch.zeros(len(tok_donor), dtype=torch.bool, device=device)
        if new_ids:
            new_id_mask[torch.tensor(new_ids, dtype=torch.long, device=device)] = True
        mask_shared_b = not args.no_s2_mask_shared
        if args.arm == "interface_ce":
            use_fp32 = _enable_fp32_student_if_headroom(student, device)
            opt_b = trainer.prepare_stage2_optimizer(student)
            _set_grad_ckpt(student, use_fp32)
            mask_embs = [student.get_input_embeddings().weight, student.get_output_embeddings().weight] if mask_shared_b else []
        else:
            for p in student.parameters():
                p.requires_grad_(False)
            lora_p = inject_lora_adapters(student, rank=args.lora_rank, alpha=float(args.lora_rank * 2))
            emb_p = []
            seen_e = set()
            for mod_e in (student.get_input_embeddings(), student.get_output_embeddings()):
                for p in mod_e.parameters():
                    if id(p) not in seen_e:
                        p.data = p.data.float()
                        p.requires_grad_(True)
                        emb_p.append(p)
                        seen_e.add(id(p))
            mask_embs = emb_p if mask_shared_b else []
            _set_grad_ckpt(student, True)
            emb_lr_b = args.lora_lr if mask_shared_b else args.stage2_lr
            emb_wd_b = 0.0 if mask_shared_b else 0.01
            opt_b = torch.optim.AdamW(
                [
                    {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.01},
                    {"params": emb_p, "lr": emb_lr_b, "weight_decay": emb_wd_b},
                ]
            )
        sched_b = make_cosine_scheduler(opt_b, tot_steps)
        trainable_b = [p for p in student.parameters() if p.requires_grad]
        student.train()
        for step in range(1, tot_steps + 1):
            batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
            opt_b.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            ce_val = _batched_donor_ce_backward(student, valid, device)
            with torch.no_grad():
                for w_e in mask_embs:
                    if w_e.grad is not None and w_e.shape[0] == len(tok_donor):
                        w_e.grad[~new_id_mask] = 0.0
            torch.nn.utils.clip_grad_norm_(trainable_b, 1.0)
            opt_b.step()
            sched_b.step()
            if step == 1 or step % max(1, tot_steps // 6) == 0 or step == tot_steps:
                s1_hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), "ce": round(ce_val, 4)})
                print(f"  [Coarser-{args.arm:12s} {step:4d}/{tot_steps}] ce={ce_val:.4f}", flush=True)
        _set_grad_ckpt(student, False)
        del opt_b, trainer
        torch.cuda.empty_cache()
        if args.arm == "lora_ce":
            merge_lora_adapters(student)
        student.to(dtype=dtype)
        ev_fin = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_fin3 = evaluate_unseen_3digit_arith(student, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_fin_ex = run_extra_acl_suite(student, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
        print(f"  [{arm_out_key} Final] GSM8K={ev_fin['acc_pct']}% (strict {ev_fin['strict_hash_pct']}%, emit={ev_fin['token_emission_pct']}%) | Unseen3D={ev_fin3['unseen_3dig_acc_pct']}% | extra={_summarize_extra(ev_fin_ex)}", flush=True)
        results.setdefault("coarser_two_stage", {})[arm_out_key] = {
            "gsm8k": ev_fin, "unseen_3dig": ev_fin3, "extra": ev_fin_ex, "stage1_history": s1_hist,
        }
        save_json_atomic(out_path, results)
        return

    if args.arm in ("unfrozen_cpt", "focus_cpt", "omp_cpt", "tokalign"):
        student = trainer.install_materialized_tables(copy.deepcopy(base_model))
        focus_step0 = None
        if args.arm in ("focus_cpt", "omp_cpt"):
            sh_b_t = torch.tensor(sorted(set(shared_d2b.values())), dtype=torch.long, device=device)
            if args.arm == "focus_cpt":
                f_e, f_w = focus_initialize_rows(
                    trainer.E_base, trainer.W_base, sh_b_t, trainer.sub_ids, trainer.sub_lens, topk=64, temperature=0.05
                )
            else:
                f_e, f_w = omp_initialize_rows(
                    trainer.E_base, trainer.W_base, sh_b_t, trainer.sub_ids, trainer.sub_lens, n_anchors=16
                )
            new_t = torch.tensor(new_ids, dtype=torch.long, device=device)
            with torch.no_grad():
                student.get_input_embeddings().weight[new_t] = f_e.to(dtype=student.get_input_embeddings().weight.dtype)
                student.get_output_embeddings().weight[new_t] = f_w.to(dtype=student.get_output_embeddings().weight.dtype)
            ev_f0 = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
            focus_step0 = ev_f0
            print(f"  [{args.arm} Step-0] GSM8K={ev_f0['acc_pct']}% (emit={ev_f0['token_emission_pct']}%)", flush=True)

        # Free teacher + trainer before full-model AdamW to prevent OOM on 7B+ models!
        new_id_mask = torch.zeros(len(tok_donor), dtype=torch.bool, device=device)
        if new_ids:
            new_id_mask[torch.tensor(new_ids, dtype=torch.long, device=device)] = True
        del base_model, trainer
        torch.cuda.empty_cache()

        ev_tok_s1 = None
        if args.arm == "tokalign":
            # Stage 1: Freeze backbone 100%, train ONLY new embedding & lm_head rows for s1_steps!
            for p in student.parameters():
                p.requires_grad_(False)
            in_w = student.get_input_embeddings().weight
            out_w = student.get_output_embeddings().weight
            in_w.requires_grad_(True)
            out_w.requires_grad_(True)
            opt1 = torch.optim.AdamW([in_w, out_w], lr=args.lr, weight_decay=0.01)
            sched1 = make_cosine_scheduler(opt1, s1_steps)
            student.train()
            for step in range(1, s1_steps + 1):
                batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
                opt1.zero_grad(set_to_none=True)
                valid = [a for a in batch if len(a.donor_ids) >= 2]
                ce_val = _batched_donor_ce_backward(student, valid, device)
                # Keep shared rows frozen during TokAlign Stage 1 (only update new donor rows!)
                with torch.no_grad():
                    if in_w.grad is not None:
                        in_w.grad[~new_id_mask] = 0.0
                    if out_w.grad is not None:
                        out_w.grad[~new_id_mask] = 0.0
                torch.nn.utils.clip_grad_norm_([in_w, out_w], 1.0)
                opt1.step()
                sched1.step()
                if step == 1 or step % max(1, s1_steps // 6) == 0 or step == s1_steps:
                    s1_hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), "ce": round(ce_val, 4)})
                    print(f"  [TokAlign-S1   {step:4d}/{s1_steps}] ce={ce_val:.4f}", flush=True)
            ev_tok_s1 = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
            print(f"  [TokAlign After S1] GSM8K={ev_tok_s1['acc_pct']}% (emit={ev_tok_s1['token_emission_pct']}%)", flush=True)
            tot_steps = s2_steps
        else:
            tot_steps = s1_steps + s2_steps

        n_params = sum(p.numel() for p in student.parameters())
        use_fp32 = (n_params <= 4_500_000_000) and _enable_fp32_student_if_headroom(student, device)
        _set_grad_ckpt(student, True)
        for p in student.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(student.parameters(), lr=args.stage2_lr, weight_decay=0.01, foreach=False)
        sched = make_cosine_scheduler(opt, tot_steps)
        student.train()
        for step in range(1, tot_steps + 1):
            batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
            opt.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            ce_val = _batched_donor_ce_backward(student, valid, device)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            if step == 1 or step % max(1, tot_steps // 6) == 0 or step == tot_steps:
                s2_hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), "ce": round(ce_val, 4)})
                print(f"  [{args.arm:13s} {step:4d}/{tot_steps}] ce={ce_val:.4f}", flush=True)
            global_step = (s1_steps + step) if args.arm == "tokalign" else step
            if global_step in milestones and step < tot_steps:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                _set_grad_ckpt(student, False)
                mg = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
                mex = run_extra_acl_suite(student, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
                milestone_evals[str(global_step)] = {"step": global_step, "gsm8k": mg, "extra": mex}
                print(f"  [Milestone {arm_out_key} step={global_step}] GSM8K={mg['acc_pct']}% | extra={_summarize_extra(mex)}", flush=True)
                _set_grad_ckpt(student, True)
                student.train()
        _set_grad_ckpt(student, False)
        del opt
        torch.cuda.empty_cache()
        student.to(dtype=dtype)
        ev_fin = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_fin3 = evaluate_unseen_3digit_arith(student, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_fin_ex = run_extra_acl_suite(student, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
        print(f"  [{arm_out_key} Final] GSM8K={ev_fin['acc_pct']}% (emit={ev_fin['token_emission_pct']}%) | Unseen3D={ev_fin3['unseen_3dig_acc_pct']}% | extra={_summarize_extra(ev_fin_ex)}", flush=True)
        results.setdefault("coarser_two_stage", {})[arm_out_key] = {
            "gsm8k": ev_fin, "unseen_3dig": ev_fin3, "extra": ev_fin_ex,
            "focus_step0": focus_step0, "stage1_gsm8k": ev_tok_s1,
            "stage1_history": s1_hist, "stage2_history": s2_hist,
            "milestones": milestone_evals,
        }
        save_json_atomic(out_path, results)
        return

    # STAGE 1: Closed-Loop Full-Vocab Donor + Frozen Teacher Feedback KL
    sched1 = make_cosine_scheduler(trainer.opt_stage1, s1_steps)
    for step in range(1, s1_steps + 1):
        batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
        m = trainer.stage1_closed_loop_step(batch, priority_slots=num_slots_t)
        sched1.step()
        if step == 1 or step % max(1, s1_steps // 8) == 0 or step == s1_steps:
            geom = trainer.audit_geometry(num_slots or None)
            s1_hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), **m, **geom})
            print(
                f"  [S1-ClosedLoop {args.arm:16s} {step:4d}/{s1_steps}] total={m['total_loss']:.3f} "
                f"loop_ce={m['loop_ce']:.3f} fb_kl={m['feedback_kl']:.3f} E_dig={geom.get('E_dig', -1):.4f} WUmax={geom.get('wu_max_norm_ratio', 0):.2f}x",
                flush=True,
            )

    student = trainer.install_materialized_tables(copy.deepcopy(base_model))
    del sched1
    trainer.release_stage1_memory()
    ev_s1 = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
    ev_s1_3 = evaluate_unseen_3digit_arith(student, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
    print(f"  [After Stage 1 {args.arm}] GSM8K={ev_s1['acc_pct']}% (emit={ev_s1['token_emission_pct']}%, exp={ev_s1['item_exposure_pct']}%) | Unseen3D={ev_s1_3['unseen_3dig_acc_pct']}%", flush=True)

    ev_s2, ev_s2_3 = None, None
    ev_s2_ex = {}
    if args.arm != "stage1_only" and s2_steps > 0:
        if args.s2_lora_rank > 0:
            use_fp32 = False
            for p in student.parameters():
                p.requires_grad_(False)
            lora_p = inject_lora_adapters(student, rank=args.s2_lora_rank, alpha=float(args.s2_lora_rank * 2))
            emb_p = []
            seen_e = set()
            for mod_e in (student.get_input_embeddings(), student.get_output_embeddings()):
                for p in mod_e.parameters():
                    if id(p) not in seen_e:
                        p.data = p.data.float()
                        p.requires_grad_(True)
                        emb_p.append(p)
                        seen_e.add(id(p))
            emb_wd = 0.0 if (not args.no_s2_mask_shared) else 0.01
            opt2 = torch.optim.AdamW(
                [
                    {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.01},
                    {"params": emb_p, "lr": args.lora_lr * args.s2_emb_lr_mult, "weight_decay": emb_wd},
                ]
            )
            _set_grad_ckpt(student, True)
        else:
            use_fp32 = _enable_fp32_student_if_headroom(student, device, full_backbone=args.s2_full_backbone)
            opt2 = trainer.prepare_stage2_optimizer(student)
            _set_grad_ckpt(student, True if (use_fp32 or args.s2_full_backbone) else False)
        sched2 = make_cosine_scheduler(opt2, s2_steps)
        for step in range(1, s2_steps + 1):
            batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
            m2 = trainer.stage2_pure_distill_step(student, opt2, batch, prefix_teacher=prefix_teacher_mixed, base_to_first_donor=b2d_map)
            sched2.step()
            if step == 1 or step % max(1, s2_steps // 6) == 0 or step == s2_steps:
                s2_hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), **m2})
                print(
                    f"  [S2-Polish     {arm_out_key:16s} {step:4d}/{s2_steps}] total={m2['stage2_total_loss']:.3f} "
                    f"sp_kl={m2['split_prefix_kl']:.3f} sync_kl={m2['sync_proj_kl']:.3f} donor_ce={m2['donor_ce']:.3f}",
                    flush=True,
                )
            global_step = s1_steps + step
            if global_step in milestones and step < s2_steps:
                opt2.zero_grad(set_to_none=True)
                _set_grad_ckpt(student, False)
                base_model.to("cpu")
                torch.cuda.empty_cache()
                mg = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=min(48, args.eval_bs), add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
                mex = run_extra_acl_suite(student, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=min(48, args.eval_bs), add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
                milestone_evals[str(global_step)] = {"step": global_step, "gsm8k": mg, "extra": mex}
                print(f"  [Milestone {arm_out_key} step={global_step}] GSM8K={mg['acc_pct']}% | extra={_summarize_extra(mex)}", flush=True)
                base_model.to(device)
                torch.cuda.empty_cache()
                _set_grad_ckpt(student, True if (use_fp32 or args.s2_full_backbone or args.s2_lora_rank > 0) else False)
        _set_grad_ckpt(student, False)
        del opt2, base_model, trainer
        torch.cuda.empty_cache()
        if args.s2_lora_rank > 0:
            merge_lora_adapters(student)
        student.to(dtype=dtype)
        ev_s2 = evaluate_gsm8k(student, tok_donor, gsm_items, device, tracked_token_set=num_donor_set, unseen_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_s2_3 = evaluate_unseen_3digit_arith(student, tok_donor, heldout_3dig, device, tracked_token_set=unseen_donor_ids, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only)
        ev_s2_ex = run_extra_acl_suite(student, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos, override_eos_ids=donor_eos_only) if args.eval_extra else {}
        print(f"  [After Stage 2 {arm_out_key}] GSM8K={ev_s2['acc_pct']}% (emit={ev_s2['token_emission_pct']}%, exp={ev_s2['item_exposure_pct']}%) | Unseen3D={ev_s2_3['unseen_3dig_acc_pct']}% | extra={_summarize_extra(ev_s2_ex)}", flush=True)

    results.setdefault("coarser_two_stage", {})[arm_out_key] = {
        "base_model": base_id, "donor_tokenizer": donor_id, "arm": args.arm, "arm_tag": arm_out_key,
        "s1_steps": s1_steps, "s2_steps": s2_steps, "joint_mixed": bool(args.joint_mixed),
        "s2_full_backbone": bool(args.s2_full_backbone),
        "bottom_k_layers": args.bottom_k_layers, "top_k_layers": args.top_k_layers, "s2_emb_lr_mult": args.s2_emb_lr_mult,
        "stage1_gsm8k": ev_s1, "stage1_unseen3d": ev_s1_3,
        "stage2_gsm8k": ev_s2, "stage2_unseen3d": ev_s2_3,
        "stage2_extra": ev_s2_ex if ev_s2 is not None else {},
        "stage1_history": s1_hist, "stage2_history": s2_hist,
        "milestones": milestone_evals,
    }
    save_json_atomic(out_path, results)


# =============================================================================
# MODE 3: FINER SPLIT v2 (Pure Byte-Consistent Teacher Distillation vs. Hard CE)
# Supports --prose-only (0% math!) to expose CE drift vs. zero-drift teacher KL!
# =============================================================================
def run_finer_split_v2(args, device: torch.device, results: Dict, out_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    arm_key_chk = args.arm_tag if args.arm_tag else (f"{args.arm}_prose" if args.prose_only else args.arm)
    if (not args.force_rerun) and (arm_key_chk in results.get("finer_split_v2", {})):
        print(f"  [SKIP] finer_split_v2 arm='{arm_key_chk}' already saved in {out_path.name}.", flush=True)
        return

    base_id = resolve_hf_model(args.base_model or "meta-llama/Llama-3.1-8B-Instruct")
    donor_id = resolve_hf_model(args.donor_tokenizer or "Qwen/Qwen2.5-7B-Instruct")
    math_ratio = 0.0 if args.prose_only else args.math_ratio
    print("=" * 80, flush=True)
    print(f"[LOOP-Align v2 | finer_split_v2] {base_id} -> {donor_id} | Arm={args.arm} | math_ratio={math_ratio}", flush=True)
    print("=" * 80, flush=True)

    tok_base = AutoTokenizer.from_pretrained(base_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    tok_donor = AutoTokenizer.from_pretrained(donor_id, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
    base_bytes, donor_bytes, shared_d2b, new_ids, new_subs = build_vocab_mapping(
        tok_base, tok_donor, max_subtokens=args.max_subtokens
    )
    new_set = set(new_ids)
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

    donor_surf_to_id: Dict[bytes, int] = {}
    for d_tid, d_b in donor_bytes.items():
        if d_b and d_b not in donor_surf_to_id:
            donor_surf_to_id[d_b] = int(d_tid)
    probe_b = tok_base.encode("the", add_special_tokens=False)
    probe_d = tok_donor.encode("the", add_special_tokens=False)
    is_sp_base = bool(probe_b and isinstance(tok_base.convert_ids_to_tokens(int(probe_b[0])), str) and tok_base.convert_ids_to_tokens(int(probe_b[0])).startswith("\u2581"))
    is_sp_donor = bool(probe_d and isinstance(tok_donor.convert_ids_to_tokens(int(probe_d[0])), str) and tok_donor.convert_ids_to_tokens(int(probe_d[0])).startswith("\u2581"))
    sp_anchor_ids = tok_donor.encode("a", add_special_tokens=False) if is_sp_donor else []

    def _first_donor_id(rem: bytes) -> Optional[int]:
        if rem in donor_surf_to_id:
            return donor_surf_to_id[rem]
        if is_sp_donor:
            if rem.startswith(b" ") and len(rem) > 1:
                try:
                    ids = tok_donor.encode(rem[1:].decode("utf-8"), add_special_tokens=False)
                    if ids:
                        return int(ids[0])
                except UnicodeDecodeError:
                    pass
            try:
                s_dec = rem.decode("utf-8")
                ids = tok_donor.encode("a" + s_dec, add_special_tokens=False)
                if len(ids) > len(sp_anchor_ids) and ids[: len(sp_anchor_ids)] == sp_anchor_ids:
                    return int(ids[len(sp_anchor_ids)])
            except UnicodeDecodeError:
                pass
            return donor_surf_to_id.get(rem[:1])
        try:
            ids = tok_donor.encode(rem.decode("utf-8"), add_special_tokens=False)
            if ids:
                return int(ids[0])
        except UnicodeDecodeError:
            pass
        return donor_surf_to_id.get(rem[:1])

    prefix_teacher = PrefixTrieTeacher(base_bytes, _first_donor_id, len(tok_donor))
    cal_texts = load_multilingual_corpus(
        args.cal_corpus,
        n_docs=200 if args.smoke else args.cal_docs, seed=args.seed, math_ratio=math_ratio
    )
    aligned_pool: List[ByteAlignmentResult] = []
    for txt in cal_texts:
        txt_b = (" " + txt) if (is_sp_donor and not is_sp_base) else txt
        b_ids = tok_base.encode(txt_b, add_special_tokens=base_has_bos)[: args.seq_len]
        d_raw = tok_donor.encode(txt, add_special_tokens=False)
        d_ids = ([donor_bos_slot] + d_raw)[: args.seq_len] if (base_has_bos and donor_bos_slot is not None) else d_raw[: args.seq_len]
        if len(d_ids) < 16:
            continue
        aln = align_base_and_donor_tokens(b_ids, d_ids, base_bytes, donor_bytes, new_donor_id_set=new_set)
        if aln.split_targets:
            aligned_pool.append(aln)
    print(f"  Aligned {len(aligned_pool)} split docs (corpus={args.cal_corpus}, prose_only={args.prose_only}, new_ids={len(new_ids)}).", flush=True)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))).to(device)
    student_model = copy.deepcopy(teacher_model)
    use_fp32 = False

    b2d_map = build_base_to_first_donor_map(
        base_vocab_size=teacher_model.get_output_embeddings().weight.shape[0],
        base_bytes=base_bytes,
        shared_donor_to_base=shared_d2b,
        donor_encode_first_id=_first_donor_id,
        donor_vocab_size=len(tok_donor),
        device=device,
    )

    ce_w = 0.0 if args.arm == "pure_distill" else (0.25 if args.arm == "hybrid_distill" else 1.0)
    cfg = LoopAlignConfig(
        stage2_lr=args.stage2_lr, stage2_unfreeze_top_k_layers=args.top_k_layers,
        stage2_full_backbone=args.s2_full_backbone,
        stage2_unfreeze_embeddings=True,
        stage2_split_kl_weight=float(args.split_kl_w), stage2_sync_kl_weight=1.0, stage2_use_shared_sync_kl=False,
        stage2_ce_weight=ce_w,
        topk_kl=256, use_bf16_backbone=(device.type == "cuda"),
    )
    milestones = _parse_milestones(args.eval_milestones)
    milestone_evals: Dict[str, Dict] = {}
    arm_key = args.arm_tag if args.arm_tag else (f"{args.arm}_prose" if args.prose_only else args.arm)
    trainer = LoopAlignTrainer(
        base_model=teacher_model, donor_vocab_size=len(tok_donor), shared_donor_to_base=shared_d2b,
        new_donor_ids=new_ids, new_donor_subtokens=new_subs, cfg=cfg, device=device,
    )
    student_model = trainer.install_materialized_tables(student_model)

    gsm_items = load_gsm8k_eval(32 if args.smoke else args.eval_n)
    eval_prepend_bos = donor_bos_slot if (base_has_bos and tok_donor.bos_token_id is None) else None
    eval_add_sp = base_has_bos and (tok_donor.bos_token_id is not None)

    if "finer_native_gsm8k" not in results:
        nat = evaluate_gsm8k(teacher_model, tok_base, gsm_items, device, batch_size=args.eval_bs, add_special_tokens=base_has_bos)
        results["finer_native_gsm8k"] = nat
        if args.eval_extra:
            results["finer_native_extra"] = run_extra_acl_suite(teacher_model, tok_base, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=base_has_bos)
        save_json_atomic(out_path, results)
        print(f"  [Native] GSM8K={nat['acc_pct']}% (strict {nat['strict_hash_pct']}%, n={nat['n']}) | extra={_summarize_extra(results.get('finer_native_extra', {}))}", flush=True)
    if "finer_pre_stage2_gsm8k" not in results:
        pre = evaluate_gsm8k(student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=args.eval_bs, add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only)
        results["finer_pre_stage2_gsm8k"] = pre
        if args.eval_extra:
            results["finer_pre_stage2_extra"] = run_extra_acl_suite(student_model, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs, add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only)
        save_json_atomic(out_path, results)
        print(f"  [Pre-Stage2] GSM8K={pre['acc_pct']}% (strict {pre['strict_hash_pct']}%, n={pre['n']}) | extra={_summarize_extra(results.get('finer_pre_stage2_extra', {}))}", flush=True)

    if args.arm == "tokalign":
        # TokAlign (ACL 2025) fair symmetric two-stage baseline on Finer-Split:
        #   Stage 1 (first half): freeze backbone + shared embeddings, train ONLY new donor rows
        #                         (masking ~new_id_mask & weight_decay=0.0 so shared rows stay intact!)
        #   Stage 2 (second half): unfreeze full backbone + embeddings (lr=args.stage2_lr)
        del teacher_model, trainer
        torch.cuda.empty_cache()
        if sum(p.numel() for p in student_model.parameters()) > 4_500_000_000 and device.type == "cuda":
            student_model.to(dtype=torch.bfloat16)
        n_steps = 30 if args.smoke else args.s2_steps
        s1_n = max(1, min(args.s1_steps, n_steps // 2)) if args.s1_steps > 0 else max(1, n_steps // 2)
        s2_n = max(1, n_steps - s1_n)
        rng = random.Random(args.seed)
        hist: List[Dict] = []
        t0 = time.time()

        new_id_mask = torch.zeros(len(tok_donor), dtype=torch.bool, device=device)
        if new_ids:
            new_id_mask[torch.tensor(new_ids, dtype=torch.long, device=device)] = True

        # Stage 1: Frozen backbone & frozen shared embeddings; train ONLY new_id_mask rows in FP32
        for p in student_model.parameters():
            p.requires_grad_(False)
        emb_p = []
        seen_e = set()
        for mod_e in (student_model.get_input_embeddings(), student_model.get_output_embeddings()):
            for p in mod_e.parameters():
                if id(p) not in seen_e:
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    emb_p.append(p)
                    seen_e.add(id(p))
        opt1 = torch.optim.AdamW(emb_p, lr=args.lr, weight_decay=0.0)
        sched1 = make_cosine_scheduler(opt1, s1_n)
        student_model.train()
        for step in range(1, s1_n + 1):
            batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
            opt1.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            ce_sum = _batched_donor_ce_backward(student_model, valid, device)
            if valid:
                with torch.no_grad():
                    for p in emb_p:
                        if p.grad is not None and p.shape[0] == len(tok_donor):
                            p.grad[~new_id_mask] = 0.0
                torch.nn.utils.clip_grad_norm_(emb_p, 1.0)
                opt1.step()
            sched1.step()
            if step == 1 or step == s1_n:
                hist.append({"step": step, "stage": 1, "elapsed_sec": round(time.time() - t0, 1), "donor_ce": ce_sum})
                print(f"  [Finer-v2 tokalign-S1     {step:4d}/{s1_n}] ce={ce_sum:.3f}", flush=True)
            if step in milestones and step < n_steps:
                mg = evaluate_gsm8k(
                    student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=min(48, args.eval_bs),
                    add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
                )
                mex = run_extra_acl_suite(
                    student_model, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=min(48, args.eval_bs),
                    add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
                ) if args.eval_extra else {}
                milestone_evals[str(step)] = {"step": step, "gsm8k": mg, "extra": mex}
                print(f"  [Milestone {arm_key} step={step}] GSM8K={mg['acc_pct']}% | extra={_summarize_extra(mex)}", flush=True)
                student_model.train()

        # Stage 2: Full-model unfrozen CPT for remaining half of budget
        if sum(p.numel() for p in student_model.parameters()) > 4_500_000_000 and device.type == "cuda":
            student_model.to(dtype=torch.bfloat16)
        _set_grad_ckpt(student_model, True)
        for p in student_model.parameters():
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(student_model.parameters(), lr=args.stage2_lr, weight_decay=0.01, foreach=False)
        sched2 = make_cosine_scheduler(opt2, s2_n)
        for step in range(1, s2_n + 1):
            batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
            opt2.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            ce_sum = _batched_donor_ce_backward(student_model, valid, device)
            if valid:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
                opt2.step()
            sched2.step()
            if step == 1 or step % max(1, s2_n // 4) == 0 or step == s2_n:
                hist.append({"step": s1_n + step, "stage": 2, "elapsed_sec": round(time.time() - t0, 1), "donor_ce": ce_sum})
                print(f"  [Finer-v2 tokalign-S2     {step:4d}/{s2_n}] ce={ce_sum:.3f}", flush=True)
            global_step = s1_n + step
            if global_step in milestones and step < s2_n:
                _set_grad_ckpt(student_model, False)
                mg = evaluate_gsm8k(
                    student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=min(48, args.eval_bs),
                    add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
                )
                mex = run_extra_acl_suite(
                    student_model, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=min(48, args.eval_bs),
                    add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
                ) if args.eval_extra else {}
                milestone_evals[str(global_step)] = {"step": global_step, "gsm8k": mg, "extra": mex}
                print(f"  [Milestone {arm_key} step={global_step}] GSM8K={mg['acc_pct']}% | extra={_summarize_extra(mex)}", flush=True)
                _set_grad_ckpt(student_model, True)
                student_model.train()
        _set_grad_ckpt(student_model, False)
        del opt2
        torch.cuda.empty_cache()
        student_model.to(dtype=dtype)
        post = evaluate_gsm8k(
            student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
        )
        post_ex = (
            run_extra_acl_suite(
                student_model, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs,
                add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
            )
            if args.eval_extra
            else {}
        )
        print(f"  [Post-Stage2 {arm_key}] GSM8K={post['acc_pct']}% (strict {post['strict_hash_pct']}%, mean_toks={post['mean_gen_toks']}) | extra={_summarize_extra(post_ex)}", flush=True)
        results.setdefault("finer_split_v2", {})[arm_key] = {
            "base_model": base_id, "donor_tokenizer": donor_id, "arm": args.arm, "arm_tag": arm_key,
            "prose_only": bool(args.prose_only), "top_k_layers": args.top_k_layers,
            "n_steps": n_steps, "post_stage2_gsm8k": post, "post_stage2_extra": post_ex, "history": hist,
            "milestones": milestone_evals,
        }
        save_json_atomic(out_path, results)
        return

    if args.arm == "lora_ce":
        # LoRA-CE (r=32, alpha=64, Hu et al. 2022) baseline on Finer-Split
        del teacher_model, trainer
        torch.cuda.empty_cache()
        if sum(p.numel() for p in student_model.parameters()) > 4_500_000_000 and device.type == "cuda":
            student_model.to(dtype=torch.bfloat16)
        for p in student_model.parameters():
            p.requires_grad_(False)
        lora_p = inject_lora_adapters(student_model, rank=args.lora_rank, alpha=float(args.lora_rank * 2))
        emb_p = []
        seen_e = set()
        for mod_e in (student_model.get_input_embeddings(), student_model.get_output_embeddings()):
            for p in mod_e.parameters():
                if id(p) not in seen_e:
                    p.data = p.data.float()
                    p.requires_grad_(True)
                    emb_p.append(p)
                    seen_e.add(id(p))
        _set_grad_ckpt(student_model, True)
        opt2 = torch.optim.AdamW(
            [
                {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.01},
                {"params": emb_p, "lr": args.stage2_lr, "weight_decay": 0.01},
            ]
        )
    elif args.arm == "full_cpt":
        # Full-model unfrozen Hard-CE baseline (frees teacher first to avoid 8B OOM!)
        del teacher_model, trainer
        torch.cuda.empty_cache()
        if sum(p.numel() for p in student_model.parameters()) > 4_500_000_000 and device.type == "cuda":
            student_model.to(dtype=torch.bfloat16)
        _set_grad_ckpt(student_model, True)
        for p in student_model.parameters():
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(student_model.parameters(), lr=args.stage2_lr, weight_decay=0.01, foreach=False)
    else:
        use_fp32 = _enable_fp32_student_if_headroom(student_model, device, full_backbone=args.s2_full_backbone)
        opt2 = trainer.prepare_stage2_optimizer(student_model)
        _set_grad_ckpt(student_model, True if (use_fp32 or args.s2_full_backbone) else False)
    n_steps = 30 if args.smoke else args.s2_steps
    sched2 = make_cosine_scheduler(opt2, n_steps)
    rng = random.Random(args.seed)
    hist: List[Dict] = []
    t0 = time.time()

    for step in range(1, n_steps + 1):
        batch = [rng.choice(aligned_pool) for _ in range(args.batch_seqs)]
        if args.arm in ("ce", "full_cpt", "lora_ce"):
            student_model.train()
            opt2.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            ce_sum = _batched_donor_ce_backward(student_model, valid, device)
            if valid:
                torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
                opt2.step()
            m = {"stage2_total_loss": ce_sum, "split_prefix_kl": 0.0, "sync_proj_kl": 0.0, "donor_ce": ce_sum}
        elif args.arm == "uld":
            # ULD (Boizard et al., 2024): L_CE + L_ULD (descending-sorted top-512 Wasserstein/L1)
            student_model.train()
            opt2.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            tot_v, uld_v, ce_v = 0.0, 0.0, 0.0
            for aln in valid:
                b_t = torch.tensor(aln.base_ids, dtype=torch.long, device=device).unsqueeze(0)
                d_t = torch.tensor(aln.donor_ids, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        z_b = teacher_model(input_ids=b_t, use_cache=False).logits.squeeze(0).float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_s = student_model(input_ids=d_t, use_cache=False).logits.squeeze(0).float()
                l_ce = F.cross_entropy(z_s[:-1], d_t[0, 1:])
                pairs = [(bp, dp) for (bp, dp) in aln.all_sync_pairs if bp < z_b.shape[0] and dp < z_s.shape[0]]
                for b_pre, d_pre_list, _, _ in aln.split_targets:
                    for dp in d_pre_list:
                        if b_pre < z_b.shape[0] and dp < z_s.shape[0]:
                            pairs.append((b_pre, dp))
                if pairs:
                    bp_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
                    dp_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
                    l_u = uld_sorted_wasserstein_loss(z_b[bp_t], z_s[dp_t], topk=512)
                else:
                    l_u = torch.zeros((), dtype=torch.float32, device=device)
                loss = (l_ce + l_u) / float(len(valid))
                loss.backward()
                tot_v += float(loss.detach().item())
                uld_v += float(l_u.detach().item()) / float(len(valid))
                ce_v += float(l_ce.detach().item()) / float(len(valid))
            if valid:
                torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
                opt2.step()
            m = {"stage2_total_loss": tot_v, "split_prefix_kl": uld_v, "sync_proj_kl": 0.0, "donor_ce": ce_v}
        elif args.arm == "shared_kd_ce":
            # Classic Cross-Tokenizer Boundary KD + Split Hard-CE baseline:
            # Shared-vocab KL on synchronized non-split boundaries + 1-hot CE on split spans!
            student_model.train()
            opt2.zero_grad(set_to_none=True)
            valid = [a for a in batch if len(a.donor_ids) >= 2]
            tot_v, sync_v, ce_v = 0.0, 0.0, 0.0
            for aln in valid:
                b_t = torch.tensor(aln.base_ids, dtype=torch.long, device=device).unsqueeze(0)
                d_t = torch.tensor(aln.donor_ids, dtype=torch.long, device=device).unsqueeze(0)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        z_b = teacher_model(input_ids=b_t, use_cache=False).logits.squeeze(0).float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z_s = student_model(input_ids=d_t, use_cache=False).logits.squeeze(0).float()
                sp_set = {int(dp) for _, d_pre_list, _, _ in aln.split_targets for dp in d_pre_list if dp < z_s.shape[0] - 1}
                sync_p = [
                    (bp, dp) for (bp, dp) in aln.all_sync_pairs
                    if dp not in sp_set and bp < z_b.shape[0] and dp < z_s.shape[0]
                ]
                seq_l = torch.zeros((), dtype=torch.float32, device=device)
                if sync_p and trainer._shared_b_t is not None and trainer._shared_d_t is not None:
                    bp_t = torch.tensor([p[0] for p in sync_p], dtype=torch.long, device=device)
                    dp_t = torch.tensor([p[1] for p in sync_p], dtype=torch.long, device=device)
                    l_sk, m_sk = feedback_kl_and_state_loss(
                        z_b[bp_t][:, trainer._shared_b_t],
                        z_s[dp_t][:, trainer._shared_d_t],
                        state_weight=0.0,
                        topk_kl=256,
                    )
                    seq_l = seq_l + l_sk
                    sync_v += m_sk["feedback_kl"] / float(len(valid))
                if sp_set:
                    sp_idx = torch.tensor(sorted(sp_set), dtype=torch.long, device=device)
                    l_sp_ce = F.cross_entropy(z_s[sp_idx], d_t[0, sp_idx + 1])
                else:
                    l_sp_ce = F.cross_entropy(z_s[:-1], d_t[0, 1:])
                seq_l = seq_l + l_sp_ce
                ce_v += float(l_sp_ce.detach().item()) / float(len(valid))
                (seq_l / float(len(valid))).backward()
                tot_v += float(seq_l.detach().item()) / float(len(valid))
            if valid:
                torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], 1.0)
                opt2.step()
            m = {"stage2_total_loss": tot_v, "split_prefix_kl": 0.0, "sync_proj_kl": sync_v, "donor_ce": ce_v}
        else:
            m = trainer.stage2_pure_distill_step(student_model, opt2, batch, prefix_teacher, b2d_map)
        sched2.step()

        if step == 1 or step % max(1, n_steps // 8) == 0 or step == n_steps:
            hist.append({"step": step, "elapsed_sec": round(time.time() - t0, 1), **m})
            print(
                f"  [Finer-v2 {arm_key:14s} {step:4d}/{n_steps}] total={m['stage2_total_loss']:.3f} "
                f"split_kl={m['split_prefix_kl']:.3f} sync_kl={m['sync_proj_kl']:.3f} ce={m['donor_ce']:.3f}",
                flush=True,
            )
        if step in milestones and step < n_steps:
            opt2.zero_grad(set_to_none=True)
            _set_grad_ckpt(student_model, False)
            offloaded_teacher = False
            if "teacher_model" in locals():
                teacher_model.to("cpu")
                offloaded_teacher = True
                torch.cuda.empty_cache()
            mg = evaluate_gsm8k(
                student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=min(48, args.eval_bs),
                add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
            )
            mex = (
                run_extra_acl_suite(
                    student_model, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=min(48, args.eval_bs),
                    add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
                )
                if args.eval_extra
                else {}
            )
            milestone_evals[str(step)] = {"step": step, "gsm8k": mg, "extra": mex}
            print(f"  [Milestone {arm_key} step={step}] GSM8K={mg['acc_pct']}% | extra={_summarize_extra(mex)}", flush=True)
            if offloaded_teacher:
                teacher_model.to(device)
                torch.cuda.empty_cache()
            _set_grad_ckpt(student_model, True if (use_fp32 or args.s2_full_backbone or args.arm in ("full_cpt", "lora_ce")) else False)

    _set_grad_ckpt(student_model, False)
    del opt2
    if "teacher_model" in locals():
        del teacher_model
    if "trainer" in locals():
        del trainer
    torch.cuda.empty_cache()
    if args.arm == "lora_ce":
        merge_lora_adapters(student_model)
    student_model.to(dtype=dtype)
    post = evaluate_gsm8k(
        student_model, tok_donor, gsm_items, device, tracked_token_set=new_set, batch_size=args.eval_bs,
        add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
    )
    post_ex = (
        run_extra_acl_suite(
            student_model, tok_donor, device, args.eval_extra, n_items=args.extra_n, batch_size=args.eval_bs,
            add_special_tokens=eval_add_sp, prepend_bos_id=eval_prepend_bos, override_eos_ids=donor_eos_only,
        )
        if args.eval_extra
        else {}
    )
    print(f"  [Post-Stage2 {arm_key}] GSM8K={post['acc_pct']}% (strict {post['strict_hash_pct']}%, mean_toks={post['mean_gen_toks']}) | extra={_summarize_extra(post_ex)}", flush=True)

    results.setdefault("finer_split_v2", {})[arm_key] = {
        "base_model": base_id, "donor_tokenizer": donor_id, "arm": args.arm, "arm_tag": arm_key,
        "prose_only": bool(args.prose_only), "top_k_layers": args.top_k_layers, "s2_full_backbone": bool(args.s2_full_backbone),
        "n_steps": n_steps, "post_stage2_gsm8k": post, "post_stage2_extra": post_ex, "history": hist,
        "milestones": milestone_evals,
    }
    save_json_atomic(out_path, results)


def main() -> None:
    p = argparse.ArgumentParser(description="LOOP-Align v2 Unified GPU Experiment Suite")
    p.add_argument("--mode", choices=["z31c_two_stage", "coarser_two_stage", "finer_split_v2"], required=True)
    p.add_argument(
        "--arm",
        choices=[
            "two_stage", "stage1_only", "unordered_two_stage", "unfrozen_cpt",
            "focus_cpt", "omp_cpt", "tokalign", "interface_ce", "lora_ce",
            "pure_distill", "hybrid_distill", "ce", "uld", "shared_kd_ce", "full_cpt",
        ],
        default="two_stage",
    )
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-lr", type=float, default=2e-4)
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--donor-tokenizer", type=str, default=None)
    p.add_argument("--s1-steps", type=int, default=1220)
    p.add_argument("--s2-steps", type=int, default=400)
    p.add_argument("--batch-seqs", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--cal-docs", type=int, default=22000)
    p.add_argument("--d-hidden", type=int, default=512)
    p.add_argument("--max-subtokens", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--stage2-lr", type=float, default=5e-5)
    p.add_argument("--fb-weight", type=float, default=0.5)
    p.add_argument("--s2-anchor-w", type=float, default=0.5)
    p.add_argument("--split-kl-w", type=float, default=1.0, help="Weight on byte-prefix split KL in finer_split_v2 (0.0 = Sync-KL only ablation)")
    p.add_argument("--top-k-layers", type=int, default=2)
    p.add_argument("--bottom-k-layers", type=int, default=4, help="Bottom layers unlocked in Stage-2 Dual-End polishing for coarser swaps")
    p.add_argument("--s2-emb-lr-mult", type=float, default=10.0, help="Differential embedding LR multiplier in Stage 2")
    p.add_argument("--no-s2-mask-shared", action="store_true", help="Do not freeze shared embedding rows in coarser Stage 2")
    p.add_argument("--s2-full-backbone", action="store_true", help="Unlock full backbone at low LR in Stage 2 (LP-FT)")
    p.add_argument("--s2-lora-rank", type=int, default=0, help="If >0, use frozen-backbone low-rank Stage-2 adapters merged before eval (zero serving overhead)")
    p.add_argument("--s2-ce-new-w", type=float, default=3.0, help="Extra CE weight multiplier on new donor tokens in Stage 2")
    p.add_argument("--no-residual", action="store_true", help="Disable per-row residual in Stage 1 coarser composer")
    p.add_argument("--math-ratio", type=float, default=0.70)
    p.add_argument("--prose-only", action="store_true", help="0% math web prose calibration for Stage-2 drift test")
    p.add_argument("--cal-corpus", choices=["english", "multilingual_ar_zh_en", "cross_script_ar_th_en"], default="english")
    p.add_argument("--joint-mixed", action="store_true", help="Enable unified Merge+Split Stage-2 Prefix-Trie + Shared-KL + New-CE")
    p.add_argument("--eval-milestones", type=str, default="", help="Comma-separated step milestones for scaling curves")
    p.add_argument("--arm-tag", type=str, default="", help="Optional custom result key for ablation sweeps")
    p.add_argument("--eval-n", type=int, default=250)
    p.add_argument("--eval-bs", type=int, default=64)
    p.add_argument("--eval-extra", type=str, default="", help="Comma-separated extra ACL benchmarks: mgsm_zh,hotpotqa,mmlu,humaneval")
    p.add_argument("--extra-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--force-rerun", action="store_true", help="Re-run even if arm key already exists in output JSON")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=str, default=str(REPO_ROOT / "results" / "v2_results.json"))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if args.mode == "z31c_two_stage":
        run_z31c_two_stage(args, device, results, out_path)
    elif args.mode == "coarser_two_stage":
        run_coarser_two_stage(args, device, results, out_path)
    else:
        run_finer_split_v2(args, device, results, out_path)


if __name__ == "__main__":
    main()
