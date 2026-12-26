#!/usr/bin/env python3
"""
Pretrained Hypernetwork (ZeTT) & 1-to-1 Alignment Mechanistic Audit
==================================================================================
Evaluates whether a pretrained nonlinear hypernetwork (ZeTT) exhibits early stopping,
W_U norm outliers, and U_digit collisions, and tests how ProjDigit and NormCap behave
on ZeTT and 1-to-1 anchor alignment.

  Uses official pretrained `benjamin/zett-hypernetwork-Meta-Llama-3-8B-experimental`
  (128,000/128,000 exact token-ID match with Llama-3.1-8B-Instruct; separate_out_embeddings=True,
  predicting both E_in and W_U from source embeddings).

  Part 1 (Calibration): Surface-form encoding verification on 200 held-out real Llama-3.1 tokens
               (verifying official ZeTT cosine fidelity before downstream evaluation).
  Part 2 (Numeric): High-Exposure Numeric Audit (Llama-3.1-8B, 1,100 multi-digit tokens, GSM8K [0:250]):
               - Official ZeTT (predicting multi-digit rows from single-digit surface pieces):
                 cosine, W_U norms, E(U_digit), E(U_L0,16),
                 Locked-Exposure (Raw vs 3-seed Shared-Rot vs Zero-Oracle ProjDigit vs Remove/Keep U_digit),
                 Full E_in+W_U swap (Raw vs NormCap vs ProjDigit vs NormCap+ProjDigit).
               - Cross-model 1-to-1 Nearest-Anchor Alignment (OLMo-2 -> Llama-3.1, TokAlign-style):
                 Raw vs 3-seed Shared-Rot vs Zero-Oracle ProjDigit.
  Part 3 (Lexical): High-Exposure English Lexical Audit (Llama-3.1-8B, 1,100 disjoint words from [250:550]):
               - Official ZeTT (predicting words from character/sub-piece surface forms):
                 Locked-Exposure (Raw vs 3-seed Shared-Rot vs Remove-U_const vs Keep-U_const vs
                 Zero-Oracle Weights-Only ProjL0(16d)).
  Part 4 (Cross-Tokenizer): Real Cross-Tokenizer Forward GSM8K & MGSM-zh (Llama-3.1-8B -> Qwen2.5Tok, n=250):
               - Official ZeTT predicting unshared Qwen2.5Tok tokens (E_in + W_U):
                 W_U norm ratio, live unshared emission %, Full ZeTT vs Full ZeTT + NormCap vs Locked-Exposure.
"""
from __future__ import annotations

import gc
import json
import os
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

from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from core.eval_harness import LOCAL_BENCH_DIR, extract_pred_num
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.eval_harness import _get_all_base_eos_ids
from core.eval_harness import GSM_PROMPT_FMT, extract_gsm8k_gold, load_full_gsm8k_1319, norm_num
from core.tokenizer_utils import is_pure_english_lexical_word
from cpt_bridge import (
    build_shared_haar_rotated_matrix,
    eval_gsm8k_detailed,
    residual_energy_in_subspace,
)
from omp_and_hotpot_retention import OUT_DIR, _paired_mcnemar_exact, clear_mem
from fairness_mediation_and_phi4_cpt import (
    build_targeted_subspace_mediation,
    compute_weights_only_U_L0_any,
    make_random_orthonormal_basis,
)
from normcap_dial_and_projdigit import (
    _build_orthonormal_basis_from_rows,
    energy_in_subspace_raw,
    zero_oracle_proj_out_U,
)

OUT_JSON = OUT_DIR / "zett_hypernetwork_audit_results.json"
ZETT_REPO = "benjamin/zett-hypernetwork-Meta-Llama-3-8B-experimental"

MGSM_ZH_PROMPT_FMT = (
    "问题：{q}\n"
    "请逐步推理，并在最后一行严格按照格式 '#### <数字>' 给出最终答案。\n"
    "解答："
)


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


def norm_stats(mat: torch.Tensor, base_med: float) -> Dict[str, float]:
    n = mat.float().norm(dim=-1).cpu().numpy()
    r = n / max(base_med, 1e-12)
    return {
        "median_ratio": round(float(np.median(r)), 4),
        "mean_ratio": round(float(np.mean(r)), 4),
        "p95_ratio": round(float(np.percentile(r, 95)), 4),
        "p99_ratio": round(float(np.percentile(r, 99)), 4),
        "max_ratio": round(float(np.max(r)), 4),
        "pct_gt_1p5x": round(float(np.mean(r > 1.5) * 100.0), 2),
        "pct_gt_2p0x": round(float(np.mean(r > 2.0) * 100.0), 2),
    }


def norm_cap_rows(W: torch.Tensor, cap: float) -> Tuple[torch.Tensor, Dict[str, float]]:
    Wf = W.float().cpu()
    norms = Wf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    mask = norms.squeeze(-1) > cap
    scale = torch.where(norms > cap, cap / norms, torch.ones_like(norms))
    W_out = (Wf * scale).to(dtype=W.dtype, device=W.device)
    return W_out, {
        "n_clamped": int(mask.sum().item()),
        "pct_clamped": round(float(mask.float().mean().item() * 100.0), 2),
    }


@torch.no_grad()
def predict_zett_rows(
    hypernet,
    source_embeddings_gpu: torch.Tensor,
    piece_id_lists: List[List[int]],
    maxlen: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run official ZettHypernet over padded piece-ID sequences to get (E_in, W_U) in float32 CPU."""
    N = len(piece_id_lists)
    mat = torch.full((N, maxlen), pad_id, dtype=torch.long)
    for i, seq in enumerate(piece_id_lists):
        s = seq[:maxlen] if seq else [pad_id]
        mat[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    in_chunks, out_chunks = [], []
    for s0 in range(0, N, batch_size):
        b = mat[s0 : s0 + batch_size].to(device)
        p_in, p_out, _ = hypernet(b, source_embeddings=source_embeddings_gpu)
        in_chunks.append(p_in.detach().float().cpu())
        if p_out is not None:
            out_chunks.append(p_out.detach().float().cpu())
    E_in_pred = torch.cat(in_chunks, dim=0)
    W_U_pred = torch.cat(out_chunks, dim=0) if out_chunks else E_in_pred.clone()
    return E_in_pred, W_U_pred


def make_subpiece_ids(tok_loc, tok_hn, surf: str, mode: str, forbid_tid: Optional[int] = None) -> List[int]:
    """
    Build surface-form source IDs for ZeTT:
      - 'loc_bpe':    source Llama-3 BPE encode(surf) (excluding forbid_tid by char-split if needed)
      - 'hn_tok':     ZeTT hn_tokenizer encode(surf) (with its built-in prefix behavior)
      - 'char_split': per-character source Llama-3 encode (simulating missing multi-char token)
      - 'char_split_space': prepend space token 220 + char_split (matching hn_tok space prefix)
    """
    if mode == "loc_bpe":
        ids = tok_loc.encode(surf, add_special_tokens=False)
        if forbid_tid is not None and (len(ids) == 1 and ids[0] == forbid_tid):
            ids = []
            for ch in surf:
                ids.extend(tok_loc.encode(ch, add_special_tokens=False))
        return ids
    elif mode == "hn_tok":
        ids = tok_hn.encode(surf, add_special_tokens=False)
        if forbid_tid is not None and forbid_tid in ids:
            ids = [220]
            for ch in surf:
                ids.extend(tok_loc.encode(ch, add_special_tokens=False))
        return ids
    elif mode == "char_split":
        ids = []
        for ch in surf:
            ids.extend(tok_loc.encode(ch, add_special_tokens=False))
        return ids
    elif mode == "char_split_space":
        # Preserve leading space naturally if present, else prepend 220 as hn_tok does
        ids = [] if surf.startswith(" ") else [220]
        for ch in surf:
            ids.extend(tok_loc.encode(ch, add_special_tokens=False))
        return ids
    raise ValueError(mode)


def split_word_into_2plus_bpe(tok_loc, surf: str, forbid_tid: int) -> List[int]:
    """Split a native Llama-3 token into valid subword pieces (e.g. half-word BPE or char pieces) != forbid_tid."""
    if len(surf) <= 1:
        return tok_loc.encode(surf, add_special_tokens=False)
    # Try natural midpoint BPE split first (closer to real cross-tokenizer subword segmentation!)
    lead = " " if surf.startswith(" ") else ""
    core = surf[1:] if lead else surf
    if len(core) >= 4:
        mid = len(core) // 2
        p1 = tok_loc.encode(lead + core[:mid], add_special_tokens=False)
        p2 = tok_loc.encode(core[mid:], add_special_tokens=False)
        cand = p1 + p2
        if cand and forbid_tid not in cand:
            return cand
    out = []
    for ch in surf:
        out.extend(tok_loc.encode(ch, add_special_tokens=False))
    return out


@torch.no_grad()
def eval_locked_or_full_gsm8k(
    mod,
    tok,
    prompts: List[str],
    golds: List[str],
    target_ids: List[int],
    E_orig_dev: torch.Tensor,
    W_orig_dev: torch.Tensor,
    E_new_cpu: torch.Tensor,
    W_new_cpu: Optional[torch.Tensor],
    eos_l: List[int],
    pad_id: int,
    device: torch.device,
    bs: int = 125,
    max_new_tokens: int = 320,
    locked_feedback_only: bool = True,
) -> Dict:
    """
    Evaluate GSM8K under either:
      - locked_feedback_only=True:  exact base embeddings for prompt, E_new on feedback, exact W_U frozen
      - locked_feedback_only=False: full swap of E_in (prompt + feedback) and W_U (if W_new_cpu provided)
    """
    E_emb = mod.get_input_embeddings().weight
    W_emb = mod.get_output_embeddings().weight
    tid_t = torch.tensor(target_ids, dtype=torch.long, device=device)

    E_emb.copy_(E_orig_dev)
    W_emb.copy_(W_orig_dev)
    if locked_feedback_only:
        # Prefill with exact base embeddings; decode with swapped E_in on target IDs.
        return _eval_gsm8k_feedback_or_full(
            mod, tok, prompts, golds, tid_t, E_orig_dev, W_orig_dev, E_new_cpu, W_new_cpu,
            eos_l, pad_id, device, bs=bs, max_new_tokens=max_new_tokens, locked_feedback_only=True,
        )
    else:
        E_emb[tid_t] = E_new_cpu.to(device=device, dtype=E_emb.dtype)
        if W_new_cpu is not None:
            W_emb[tid_t] = W_new_cpu.to(device=device, dtype=W_emb.dtype)
        try:
            res = _eval_gsm8k_feedback_or_full(
                mod, tok, prompts, golds, tid_t, E_orig_dev, W_orig_dev, E_new_cpu, W_new_cpu,
                eos_l, pad_id, device, bs=bs, max_new_tokens=max_new_tokens, locked_feedback_only=False,
            )
        finally:
            E_emb.copy_(E_orig_dev)
            W_emb.copy_(W_orig_dev)
        return res


@torch.no_grad()
def _eval_gsm8k_feedback_or_full(
    mod,
    tok,
    prompts: List[str],
    golds: List[str],
    tid_t: torch.Tensor,
    E_orig_dev: torch.Tensor,
    W_orig_dev: torch.Tensor,
    E_new_cpu: torch.Tensor,
    W_new_cpu: Optional[torch.Tensor],
    eos_l: List[int],
    pad_id: int,
    device: torch.device,
    bs: int = 125,
    max_new_tokens: int = 320,
    locked_feedback_only: bool = True,
) -> Dict:
    E_emb = mod.get_input_embeddings().weight
    W_emb = mod.get_output_embeddings().weight
    eos_set = set(eos_l)
    tid_set = set(tid_t.cpu().tolist())
    E_new_dev = E_new_cpu.to(device=device, dtype=E_emb.dtype)

    hits: List[int] = []
    n_tok_total = 0
    n_tok_target = 0
    n_traj_target = 0

    for s0 in range(0, len(prompts), bs):
        p_ch = prompts[s0 : s0 + bs]
        g_ch = golds[s0 : s0 + bs]
        enc = [tok.encode(p, add_special_tokens=True) for p in p_ch]
        B = len(enc)
        ml = max(len(x) for x in enc)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(enc):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1

        if locked_feedback_only:
            E_emb.copy_(E_orig_dev)
            W_emb.copy_(W_orig_dev)
        out = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)

        if locked_feedback_only:
            E_emb[tid_t] = E_new_dev

        gens: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        for bi in range(B):
            t = int(nxt[bi].item())
            if t in eos_set:
                done[bi] = True
            else:
                gens[bi].append(t)

        cur_mask = msk
        for _ in range(max_new_tokens - 1):
            if all(done):
                break
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = mod(input_ids=nxt.unsqueeze(1), attention_mask=cur_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            for bi in range(B):
                if not done[bi]:
                    t = int(nxt[bi].item())
                    if t in eos_set:
                        done[bi] = True
                    else:
                        gens[bi].append(t)

        if locked_feedback_only:
            E_emb.copy_(E_orig_dev)

        for bi, gids in enumerate(gens):
            n_tok_total += len(gids)
            hit_t = sum(1 for t in gids if t in tid_set)
            n_tok_target += hit_t
            if hit_t > 0:
                n_traj_target += 1
            txt = tok.decode(gids, skip_special_tokens=True)
            pred = extract_pred_num(txt)
            ok = 1 if (pred and norm_num(pred) == g_ch[bi]) else 0
            hits.append(ok)

    return {
        "n": len(hits),
        "acc_pct": round(float(np.mean(hits) * 100.0), 2),
        "hits": hits,
        "target_token_emit_pct": round(100.0 * n_tok_target / max(1, n_tok_total), 3),
        "target_traj_emit_pct": round(100.0 * n_traj_target / max(1, len(hits)), 2),
    }


def strip_hits(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if k != "hits"}


@torch.no_grad()
def build_1to1_nearest_shared_rows(
    tok_base,
    E_base_cpu: torch.Tensor,
    W_base_cpu: torch.Tensor,
    target_ids: List[int],
    donor_model_id: str = "allenai/OLMo-2-1124-7B-Instruct",
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """
    Cross-model 1-to-1 Token Alignment (TokAlign-style nearest shared anchor):
    For each target token present in donor (OLMo-2), find the SINGLE closest shared
    non-target anchor token in donor embedding space, and copy that anchor's exact
    base E_in and W_U row 1-to-1!
    """
    dp = resolve_model_id(donor_model_id)
    tok_d = AutoTokenizer.from_pretrained(dp, local_files_only=LOCAL_FILES_ONLY)
    mod_d = AutoModelForCausalLM.from_pretrained(dp, dtype=torch.bfloat16, local_files_only=LOCAL_FILES_ONLY)
    E_d = mod_d.get_input_embeddings().weight.detach().float().cpu()
    del mod_d
    clear_mem()

    target_set = set(target_ids)
    # Build surface -> ID maps
    base_surf: Dict[str, int] = {}
    for tid in range(min(E_base_cpu.shape[0], len(tok_base))):
        s = decode_piece_surface_fixed(tok_base, tid)
        if s and s not in base_surf:
            base_surf[s] = tid

    donor_surf: Dict[str, int] = {}
    for tid in range(min(E_d.shape[0], len(tok_d))):
        s = decode_piece_surface_fixed(tok_d, tid)
        if s and s not in donor_surf:
            donor_surf[s] = tid

    shared_b_ids, shared_d_ids = [], []
    for s, btid in base_surf.items():
        if btid in target_set:
            continue
        dtid = donor_surf.get(s)
        if dtid is not None:
            shared_b_ids.append(btid)
            shared_d_ids.append(dtid)

    A_d = F.normalize(E_d[shared_d_ids], dim=-1)  # [M, d_d]
    E_out = torch.zeros((len(target_ids), E_base_cpu.shape[1]), dtype=torch.float32)
    W_out = torch.zeros((len(target_ids), W_base_cpu.shape[1]), dtype=torch.float32)
    digit_hits = 0
    matched_in_donor = 0

    for i, btid in enumerate(target_ids):
        s = decode_piece_surface_fixed(tok_base, btid)
        dtid = donor_surf.get(s)
        if dtid is not None:
            matched_in_donor += 1
            q = F.normalize(E_d[dtid : dtid + 1], dim=-1)
            sims = (q @ A_d.T).squeeze(0)
            best_j = int(sims.argmax().item())
            chosen_b = shared_b_ids[best_j]
        else:
            # fallback: first single-char token in base
            c0 = tok_base.encode(s[0], add_special_tokens=False)[0] if s else 0
            chosen_b = c0
        cs = decode_piece_surface_fixed(tok_base, chosen_b)
        if cs and cs.isdigit() and len(cs) == 1:
            digit_hits += 1
        E_out[i] = E_base_cpu[chosen_b]
        W_out[i] = W_base_cpu[chosen_b]

    return E_out, W_out, {
        "n_shared_anchors": len(shared_b_ids),
        "n_matched_in_donor": matched_in_donor,
        "pct_mapped_to_single_digit": round(100.0 * digit_hits / max(1, len(target_ids)), 2),
    }


def main() -> None:
    t0_all = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    results = _load()
    results["experiment"] = "zett_hypernetwork_audit"
    results["zett_repo"] = ZETT_REPO

    mp = resolve_model_id("meta-llama/Llama-3.1-8B-Instruct")
    tok_l3 = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod_l3 = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod_l3.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok_l3))
    eos_l = _get_all_base_eos_ids(mod_l3, tok_l3, Vb)
    pad_id = tok_l3.pad_token_id if isinstance(tok_l3.pad_token_id, int) else eos_l[0]

    E_orig_dev = mod_l3.get_input_embeddings().weight.detach().clone()
    W_orig_dev = mod_l3.get_output_embeddings().weight.detach().clone()
    E_base_cpu = E_orig_dev.float().cpu()
    W_base_cpu = W_orig_dev.float().cpu()
    base_E_med = float(E_base_cpu.norm(dim=-1).median().item())
    base_W_med = float(W_base_cpu.norm(dim=-1).median().item())

    # Load official ZeTT hypernetwork on GPU
    print(f"[EXP] Loading official ZeTT hypernetwork: {ZETT_REPO}", flush=True)
    tok_hn = AutoTokenizer.from_pretrained(ZETT_REPO)
    hypernet = AutoModel.from_pretrained(ZETT_REPO, trust_remote_code=True).to(device).eval()
    maxlen = int(hypernet.config.hn_surface_maxlen)
    hn_pad = int(hypernet.config.pad_token_id)
    source_embs_gpu = torch.cat([E_base_cpu, W_base_cpu], dim=-1).to(device=device, dtype=torch.float32)

    # Single-digit subspace U_digit (rank 10) & weights-only U_L0,16
    sd_ids = [tok_l3.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    U_digit = _build_orthonormal_basis_from_rows(E_base_cpu[sd_ids])  # [4096, 10]
    U_L0_16 = compute_weights_only_U_L0_any(mod_l3, k=16)

    # -------------------------------------------------------------------------
    # Part 1 (Calibration): Verify ZeTT surface-form mode on 200 held-out native words
    # -------------------------------------------------------------------------
    if not results.get("calibration_sanity", {}).get("_done"):
        print("\n=== Part 1: ZeTT Surface-Form Cosine Verification ===", flush=True)
        cal_tids = []
        for tid in range(Vlim):
            s = decode_piece_surface_fixed(tok_l3, tid)
            if s and is_pure_english_lexical_word(s) and len(s.strip()) >= 5:
                cal_tids.append(tid)
                if len(cal_tids) >= 200:
                    break
        cal_surfs = [decode_piece_surface_fixed(tok_l3, t) for t in cal_tids]
        cal_audit = {}
        # Test: identity token, 2-piece BPE split, char_split, char_split_space, hn_tok_split
        modes = {
            "identity_sanity": [[t] for t in cal_tids],
            "bpe_2piece_no_prefix": [split_word_into_2plus_bpe(tok_l3, s, t) for s, t in zip(cal_surfs, cal_tids)],
            "bpe_2piece_with_220": [([220] + split_word_into_2plus_bpe(tok_l3, s, t)) if not s.startswith(" ") else split_word_into_2plus_bpe(tok_l3, s, t) for s, t in zip(cal_surfs, cal_tids)],
            "char_split_no_prefix": [make_subpiece_ids(tok_l3, tok_hn, s, "char_split") for s in cal_surfs],
            "char_split_with_220": [make_subpiece_ids(tok_l3, tok_hn, s, "char_split_space") for s in cal_surfs],
        }
        E_gt = E_base_cpu[cal_tids]
        W_gt = W_base_cpu[cal_tids]
        for mk, seqs in modes.items():
            pi, po = predict_zett_rows(hypernet, source_embs_gpu, seqs, maxlen, hn_pad, device)
            ci = float(F.cosine_similarity(pi, E_gt, dim=-1).mean().item())
            co = float(F.cosine_similarity(po, W_gt, dim=-1).mean().item())
            cal_audit[mk] = {
                "cos_Ein": round(ci, 4),
                "cos_WU": round(co, 4),
                "Ein_norm_ratio": round(float(pi.norm(dim=-1).median().item() / base_E_med), 4),
                "WU_norm_ratio": round(float(po.norm(dim=-1).median().item() / base_W_med), 4),
            }
            print(f"  [CAL] {mk:24s}: cos_Ein={ci:.4f} | cos_WU={co:.4f} | norm_in={cal_audit[mk]['Ein_norm_ratio']:.3f} | norm_out={cal_audit[mk]['WU_norm_ratio']:.3f}", flush=True)
        # Pick best non-identity split mode
        best_word_mode = max(
            ["bpe_2piece_no_prefix", "bpe_2piece_with_220", "char_split_no_prefix", "char_split_with_220"],
            key=lambda k: cal_audit[k]["cos_Ein"],
        )
        cal_audit["best_word_mode"] = best_word_mode
        cal_audit["_done"] = True
        results["calibration_sanity"] = cal_audit
        _save(results)

    # Also test numeric surface-form mode on the 1,100 native multi-digit tokens!
    num_ids = sorted(
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok_l3, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    )
    print(f"[EXP] Found {len(num_ids)} native 2-3 digit tokens on Llama-3.1-8B.", flush=True)

    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    # -------------------------------------------------------------------------
    # Part 2: High-Exposure 1,100 Multi-Digit Numeric Audit (ZeTT + 1-to-1)
    # -------------------------------------------------------------------------
    if not results.get("numeric_zett", {}).get("_done"):
        print("\n=== Part 2: Official ZeTT & 1-to-1 Alignment on 1,100 Multi-Digit Rows ===", flush=True)
        t0 = time.time()
        num_surfs = [decode_piece_surface_fixed(tok_l3, t) for t in num_ids]
        E_gt_num = E_base_cpu[num_ids]
        W_gt_num = W_base_cpu[num_ids]

        # Compare char_split (exact digits) vs char_split_space ([220]+digits) on numeric rows
        seq_plain = [[tok_l3.encode(ch, add_special_tokens=False)[0] for ch in s] for s in num_surfs]
        seq_sp = [[220] + sq for sq in seq_plain]
        pi_plain, po_plain = predict_zett_rows(hypernet, source_embs_gpu, seq_plain, maxlen, hn_pad, device)
        pi_sp, po_sp = predict_zett_rows(hypernet, source_embs_gpu, seq_sp, maxlen, hn_pad, device)
        c_plain = float(F.cosine_similarity(pi_plain, E_gt_num, dim=-1).mean().item())
        c_sp = float(F.cosine_similarity(pi_sp, E_gt_num, dim=-1).mean().item())
        print(f"  [EXP] Numeric ZeTT cosine: plain_digits={c_plain:.4f} vs [220]+digits={c_sp:.4f}", flush=True)

        if c_plain >= c_sp:
            E_zett_num, W_zett_num, num_mode_used = pi_plain, po_plain, "plain_digits"
        else:
            E_zett_num, W_zett_num, num_mode_used = pi_sp, po_sp, "space220_plus_digits"

        # Measure geometry of ZeTT numeric rows
        cos_in = float(F.cosine_similarity(E_zett_num, E_gt_num, dim=-1).mean().item())
        cos_out = float(F.cosine_similarity(W_zett_num, W_gt_num, dim=-1).mean().item())
        E_dig_zett_raw = energy_in_subspace_raw(E_zett_num, U_digit)
        E_dig_exact = energy_in_subspace_raw(E_gt_num, U_digit)
        err_U_dig = residual_energy_in_subspace(E_gt_num, E_zett_num, U_digit)
        err_U_L0 = residual_energy_in_subspace(E_gt_num, E_zett_num, U_L0_16)
        w_stats = norm_stats(W_zett_num, base_W_med)
        e_stats = norm_stats(E_zett_num, base_E_med)
        # Also check anagram collision cosine (e.g. '123' vs '321')!
        surf_to_idx = {s: i for i, s in enumerate(num_surfs)}
        anagram_cos_zett, anagram_cos_exact = [], []
        for s, i in surf_to_idx.items():
            sr = s[::-1]
            if sr != s and sr in surf_to_idx:
                j = surf_to_idx[sr]
                if i < j:
                    anagram_cos_zett.append(float(F.cosine_similarity(E_zett_num[i : i + 1], E_zett_num[j : j + 1]).item()))
                    anagram_cos_exact.append(float(F.cosine_similarity(E_gt_num[i : i + 1], E_gt_num[j : j + 1]).item()))

        print(
            f"  [EXP] ZeTT ({num_mode_used}): cos_in={cos_in:.4f}, cos_out={cos_out:.4f}, "
            f"E_dig_row={E_dig_zett_raw:.4f} (exact={E_dig_exact:.4f}), err_in_Udig={err_U_dig:.4f}, "
            f"err_in_UL0={err_U_L0:.4f}, anagram_cos={np.mean(anagram_cos_zett):.4f} (exact={np.mean(anagram_cos_exact):.4f})",
            flush=True,
        )
        print(f"  [EXP] ZeTT W_U norm stats: {w_stats}", flush=True)

        # 1. Exact baseline
        ev_exact = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_gt_num, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        # 2. Locked-Exposure: ZeTT Raw
        ev_z_raw = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_num, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        # 3. Locked-Exposure: ZeTT + Zero-Oracle ProjDigit AND Zero-Oracle ProjTopPCA(10) (breaking hypernet cone!) + Isotropic control!
        E_zett_proj = zero_oracle_proj_out_U(E_zett_num, U_digit)
        cos_proj = float(F.cosine_similarity(E_zett_proj, E_gt_num, dim=-1).mean().item())
        ev_z_proj = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_proj, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        # Zero-Oracle ProjTopPCA(10): remove top-10 SVD axes of ZeTT's own predicted numeric matrix (breaks 0.9205 hypernet cone!)
        _, _, Vh_z = torch.linalg.svd(E_zett_num.float().cpu(), full_matrices=False)
        U_zett_top10 = Vh_z[:10].T.contiguous()
        E_zett_pca10 = zero_oracle_proj_out_U(E_zett_num, U_zett_top10)
        cos_pca10 = float(F.cosine_similarity(E_zett_pca10, E_gt_num, dim=-1).mean().item())
        ev_z_pca10 = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_pca10, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        # Matched-cosine & norm independent Isotropic Noise control (breaks pairwise 0.9205 collapse!)
        g_iso = torch.Generator(device="cpu").manual_seed(2027)
        c_vec = F.cosine_similarity(E_zett_num, E_gt_num, dim=-1, eps=1e-12).clamp(-0.9999, 0.9999).unsqueeze(-1)
        e_hat = F.normalize(E_gt_num, dim=-1)
        z_noise = torch.randn(E_gt_num.shape, generator=g_iso, dtype=torch.float32)
        z_perp = z_noise - (z_noise * e_hat).sum(dim=-1, keepdim=True) * e_hat
        z_perp = F.normalize(z_perp, dim=-1)
        E_zett_iso = (c_vec * e_hat + torch.sqrt((1.0 - c_vec ** 2).clamp_min(1e-12)) * z_perp) * E_zett_num.norm(dim=-1, keepdim=True)
        ev_z_iso = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_iso, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        # High-cosine ZeTT Blend-50 (Table 9A geometry parity): Natural vs Shared-Rot vs Isotropic vs Zero-Oracle ProjTopPCA(10)
        E_zb50 = F.normalize(0.5 * F.normalize(E_gt_num, dim=-1) + 0.5 * F.normalize(E_zett_num, dim=-1), dim=-1) * E_gt_num.norm(dim=-1, keepdim=True)
        cos_zb50 = float(F.cosine_similarity(E_zb50, E_gt_num, dim=-1).mean().item())
        ev_zb50_nat = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zb50, None, eos_l, pad_id, device, locked_feedback_only=True)
        M_zb50_rot, _ = build_shared_haar_rotated_matrix(E_gt_num, E_zb50, seed=2027)
        ev_zb50_rot = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, M_zb50_rot, None, eos_l, pad_id, device, locked_feedback_only=True)
        c_b50 = F.cosine_similarity(E_zb50, E_gt_num, dim=-1, eps=1e-12).clamp(-0.9999, 0.9999).unsqueeze(-1)
        E_zb50_iso = (c_b50 * e_hat + torch.sqrt((1.0 - c_b50 ** 2).clamp_min(1e-12)) * z_perp) * E_gt_num.norm(dim=-1, keepdim=True)
        ev_zb50_iso = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zb50_iso, None, eos_l, pad_id, device, locked_feedback_only=True)
        _, _, Vh_b50 = torch.linalg.svd(E_zb50.float().cpu(), full_matrices=False)
        E_zb50_pca10 = zero_oracle_proj_out_U(E_zb50, Vh_b50[:10].T.contiguous())
        ev_zb50_pca10 = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zb50_pca10, None, eos_l, pad_id, device, locked_feedback_only=True)
        print(
            f"  [EXP] ZeTT Cone-DeCollision: Raw={ev_z_raw['acc_pct']}% | ProjDigit={ev_z_proj['acc_pct']}% | "
            f"ProjTopPCA10={ev_z_pca10['acc_pct']}% (cos={cos_pca10:.3f}) | Iso={ev_z_iso['acc_pct']}% | "
            f"Blend50 (cos={cos_zb50:.3f}): Nat={ev_zb50_nat['acc_pct']}% Rot={ev_zb50_rot['acc_pct']}% Iso={ev_zb50_iso['acc_pct']}% PCA10={ev_zb50_pca10['acc_pct']}%",
            flush=True,
        )
        # 4. Locked-Exposure: ZeTT + 3-seed Shared-Haar Orthogonal Rotation (matched cos & norm)
        rot_accs, rot_hits_s2027 = [], None
        for sd in [2027, 2028, 2029]:
            M_rot, _ = build_shared_haar_rotated_matrix(E_gt_num, E_zett_num, seed=sd)
            ev_r = eval_locked_or_full_gsm8k(
                mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, M_rot, None, eos_l, pad_id, device, locked_feedback_only=True
            )
            rot_accs.append(ev_r["acc_pct"])
            if sd == 2027:
                rot_hits_s2027 = ev_r["hits"]

        # 5. Locked-Exposure: ZeTT Direct Causal Mediation (Remove-U_digit vs Keep-U_digit vs Remove-Rand10, 3 seeds)
        rem_accs, keep_accs, rand_accs = [], [], []
        rem_hits_27, keep_hits_27, rand_hits_27 = None, None, None
        for sd in [2027, 2028, 2029]:
            M_rem, _ = build_targeted_subspace_mediation(E_gt_num, E_zett_num, U_digit, mode="remove_U", seed=sd)
            M_kp, _ = build_targeted_subspace_mediation(E_gt_num, E_zett_num, U_digit, mode="keep_U_only", seed=sd)
            U_r10 = make_random_orthonormal_basis(E_gt_num.shape[1], U_digit.shape[1], seed=sd + 9000)
            M_rnd, _ = build_targeted_subspace_mediation(E_gt_num, E_zett_num, U_r10, mode="remove_U", seed=sd)
            er = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, M_rem, None, eos_l, pad_id, device, locked_feedback_only=True)
            ek = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, M_kp, None, eos_l, pad_id, device, locked_feedback_only=True)
            en = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, M_rnd, None, eos_l, pad_id, device, locked_feedback_only=True)
            rem_accs.append(er["acc_pct"])
            keep_accs.append(ek["acc_pct"])
            rand_accs.append(en["acc_pct"])
            if sd == 2027:
                rem_hits_27, keep_hits_27, rand_hits_27 = er["hits"], ek["hits"], en["hits"]

        # 6. Full E_in + W_U Swap using ZeTT's predicted E_in AND W_U!
        W_zett_cap, cap_info = norm_cap_rows(W_zett_num, base_W_med)
        ev_full_raw = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_num, W_zett_num, eos_l, pad_id, device, locked_feedback_only=False
        )
        ev_full_proj = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_proj, W_zett_num, eos_l, pad_id, device, locked_feedback_only=False
        )
        ev_full_cap = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_num, W_zett_cap, eos_l, pad_id, device, locked_feedback_only=False
        )
        ev_full_both = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_zett_proj, W_zett_cap, eos_l, pad_id, device, locked_feedback_only=False
        )

        print(
            f"  [EXP] ZeTT Locked: Exact={ev_exact['acc_pct']}% | Raw={ev_z_raw['acc_pct']}% | "
            f"ProjDigit={ev_z_proj['acc_pct']}% (cos {cos_in:.3f}->{cos_proj:.3f}) | "
            f"Rot3s={np.mean(rot_accs):.1f}% | RemU={np.mean(rem_accs):.1f}% | KeepU={np.mean(keep_accs):.1f}% | Rand10={np.mean(rand_accs):.1f}%",
            flush=True,
        )
        print(
            f"  [EXP] ZeTT Full E_in+W_U: Raw={ev_full_raw['acc_pct']}% (emit {ev_full_raw['target_traj_emit_pct']}%) | "
            f"+ProjDigit={ev_full_proj['acc_pct']}% | +NormCap={ev_full_cap['acc_pct']}% | +Both={ev_full_both['acc_pct']}%",
            flush=True,
        )

        # 7. Cross-Model 1-to-1 Nearest-Anchor Alignment (OLMo-2 -> Llama-3.1, TokAlign-style)
        E_1to1, W_1to1, audit_1to1 = build_1to1_nearest_shared_rows(tok_l3, E_base_cpu, W_base_cpu, num_ids)
        E_1to1_proj = zero_oracle_proj_out_U(E_1to1, U_digit)
        cos_1to1 = float(F.cosine_similarity(E_1to1, E_gt_num, dim=-1).mean().item())
        cos_1to1_proj = float(F.cosine_similarity(E_1to1_proj, E_gt_num, dim=-1).mean().item())
        ev_1to1_raw = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_1to1, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        ev_1to1_proj = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, E_1to1_proj, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        M_1to1_rot, _ = build_shared_haar_rotated_matrix(E_gt_num, E_1to1, seed=2027)
        ev_1to1_rot = eval_locked_or_full_gsm8k(
            mod_l3, tok_l3, p_gsm, g_gsm, num_ids, E_orig_dev, W_orig_dev, M_1to1_rot, None, eos_l, pad_id, device, locked_feedback_only=True
        )
        print(
            f"  [EXP] 1-to-1 Nearest-Anchor (OLMo2->L3.1): cos={cos_1to1:.3f}->{cos_1to1_proj:.3f} | "
            f"E_dig={energy_in_subspace_raw(E_1to1, U_digit):.3f} | Raw={ev_1to1_raw['acc_pct']}% | "
            f"ProjDigit={ev_1to1_proj['acc_pct']}% | Rot={ev_1to1_rot['acc_pct']}%",
            flush=True,
        )

        results["numeric_zett"] = {
            "num_mode_used": num_mode_used,
            "cos_plain_digits": round(c_plain, 4),
            "cos_space220_digits": round(c_sp, 4),
            "geometry": {
                "cos_Ein_raw": round(cos_in, 4),
                "cos_WU_raw": round(cos_out, 4),
                "cos_Ein_projdigit": round(cos_proj, 4),
                "E_dig_row_raw": round(E_dig_zett_raw, 4),
                "E_dig_row_exact": round(E_dig_exact, 4),
                "err_energy_U_digit": round(err_U_dig, 4),
                "err_energy_U_L0_16": round(err_U_L0, 4),
                "anagram_cos_zett": round(float(np.mean(anagram_cos_zett)), 4),
                "anagram_cos_exact": round(float(np.mean(anagram_cos_exact)), 4),
                "Ein_norm_stats": e_stats,
                "WU_norm_stats": w_stats,
                "normcap_audit": cap_info,
            },
            "locked_exposure": {
                "exact": strip_hits(ev_exact),
                "zett_raw": strip_hits(ev_z_raw),
                "zett_projdigit": strip_hits(ev_z_proj),
                "zett_proj_top_pca10": strip_hits(ev_z_pca10),
                "zett_iso_matched_cos": strip_hits(ev_z_iso),
                "zett_blend50": {
                    "cos": round(cos_zb50, 4),
                    "natural": strip_hits(ev_zb50_nat),
                    "shared_rot": strip_hits(ev_zb50_rot),
                    "iso": strip_hits(ev_zb50_iso),
                    "proj_top_pca10": strip_hits(ev_zb50_pca10),
                    "mcnemar_iso_vs_nat": _paired_mcnemar_exact(ev_zb50_iso["hits"], ev_zb50_nat["hits"]),
                    "mcnemar_pca10_vs_nat": _paired_mcnemar_exact(ev_zb50_pca10["hits"], ev_zb50_nat["hits"]),
                },
                "mcnemar_pca10_vs_raw": _paired_mcnemar_exact(ev_z_pca10["hits"], ev_z_raw["hits"]),
                "mcnemar_iso_vs_raw": _paired_mcnemar_exact(ev_z_iso["hits"], ev_z_raw["hits"]),
                "zett_rot_3s_mean_pct": round(float(np.mean(rot_accs)), 2),
                "zett_rot_3s_std_pct": round(float(np.std(rot_accs)), 2),
                "zett_rot_3s_accs": rot_accs,
                "zett_rem_Udig_3s_mean_pct": round(float(np.mean(rem_accs)), 2),
                "zett_rem_Udig_3s_accs": rem_accs,
                "zett_keep_Udig_3s_mean_pct": round(float(np.mean(keep_accs)), 2),
                "zett_keep_Udig_3s_accs": keep_accs,
                "zett_rand10_3s_mean_pct": round(float(np.mean(rand_accs)), 2),
                "zett_rand10_3s_accs": rand_accs,
                "mcnemar_proj_vs_raw": _paired_mcnemar_exact(ev_z_proj["hits"], ev_z_raw["hits"]),
                "mcnemar_rot27_vs_raw": _paired_mcnemar_exact(rot_hits_s2027, ev_z_raw["hits"]),
                "mcnemar_remU_vs_raw": _paired_mcnemar_exact(rem_hits_27, ev_z_raw["hits"]),
                "mcnemar_keepU_vs_raw": _paired_mcnemar_exact(keep_hits_27, ev_z_raw["hits"]),
                "mcnemar_rand10_vs_raw": _paired_mcnemar_exact(rand_hits_27, ev_z_raw["hits"]),
            },
            "full_ein_wu_swap": {
                "zett_full_raw": strip_hits(ev_full_raw),
                "zett_full_projdigit": strip_hits(ev_full_proj),
                "zett_full_normcap": strip_hits(ev_full_cap),
                "zett_full_both": strip_hits(ev_full_both),
                "mcnemar_full_proj_vs_raw": _paired_mcnemar_exact(ev_full_proj["hits"], ev_full_raw["hits"]),
                "mcnemar_full_both_vs_raw": _paired_mcnemar_exact(ev_full_both["hits"], ev_full_raw["hits"]),
            },
            "one_to_one_nearest_anchor": {
                "audit": audit_1to1,
                "cos_raw": round(cos_1to1, 4),
                "cos_projdigit": round(cos_1to1_proj, 4),
                "E_dig_row_raw": round(energy_in_subspace_raw(E_1to1, U_digit), 4),
                "raw": strip_hits(ev_1to1_raw),
                "projdigit": strip_hits(ev_1to1_proj),
                "rot_s2027": strip_hits(ev_1to1_rot),
                "mcnemar_proj_vs_raw": _paired_mcnemar_exact(ev_1to1_proj["hits"], ev_1to1_raw["hits"]),
            },
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        _save(results)

    # -------------------------------------------------------------------------
    # Part 3: High-Exposure 1,100 Disjoint English Lexical Audit (ZeTT)
    # -------------------------------------------------------------------------
    if not results.get("lexical_zett", {}).get("_done"):
        print("\n=== Part 3: Official ZeTT on 1,100 Disjoint English Lexical Rows ===", flush=True)
        t0 = time.time()
        # Harvest the same disjoint 1,100 English lexical IDs from GSM8K [250:550] as second_model_protective_mediation.py.
        num_set = set(num_ids)
        lex_cnt = Counter()
        for it in gsm_all[250:550]:
            for tid in tok_l3.encode(it["answer"], add_special_tokens=False):
                if tid < Vlim and tid not in num_set:
                    s = decode_piece_surface_fixed(tok_l3, tid)
                    if s and is_pure_english_lexical_word(s) and len(s.strip()) >= 3:
                        lex_cnt[tid] += 1
        lex_ids = [t for t, _ in lex_cnt.most_common(1100)]
        lex_surfs = [decode_piece_surface_fixed(tok_l3, t) for t in lex_ids]
        E_gt_lex = E_base_cpu[lex_ids]

        # Build constituent ASCII subspace U_const (matching second_model_protective_mediation.py).
        const_tids = set()
        for s in lex_surfs:
            for ch in s:
                for ct in tok_l3.encode(ch, add_special_tokens=False):
                    if ct < Vlim:
                        const_tids.add(ct)
        U_const_lex = _build_orthonormal_basis_from_rows(E_base_cpu[sorted(const_tids)])

        # Use best non-identity split mode from calibration!
        best_wm = results["calibration_sanity"]["best_word_mode"]
        if best_wm == "bpe_2piece_no_prefix":
            lex_seqs = [split_word_into_2plus_bpe(tok_l3, s, t) for s, t in zip(lex_surfs, lex_ids)]
        elif best_wm == "bpe_2piece_with_220":
            lex_seqs = [([220] + split_word_into_2plus_bpe(tok_l3, s, t)) if not s.startswith(" ") else split_word_into_2plus_bpe(tok_l3, s, t) for s, t in zip(lex_surfs, lex_ids)]
        elif best_wm == "char_split_no_prefix":
            lex_seqs = [make_subpiece_ids(tok_l3, tok_hn, s, "char_split") for s in lex_surfs]
        else:
            lex_seqs = [make_subpiece_ids(tok_l3, tok_hn, s, "char_split_space") for s in lex_surfs]

        E_zett_lex, W_zett_lex = predict_zett_rows(hypernet, source_embs_gpu, lex_seqs, maxlen, hn_pad, device)
        cos_lex = float(F.cosine_similarity(E_zett_lex, E_gt_lex, dim=-1).mean().item())
        ev_l_raw = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, lex_ids, E_orig_dev, W_orig_dev, E_zett_lex, None, eos_l, pad_id, device, locked_feedback_only=True)
        E_zett_lex_projL0 = zero_oracle_proj_out_U(E_zett_lex, U_L0_16)
        ev_l_projL0 = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, lex_ids, E_orig_dev, W_orig_dev, E_zett_lex_projL0, None, eos_l, pad_id, device, locked_feedback_only=True)

        l_rot_accs, l_rem_accs, l_keep_accs = [], [], []
        l_rot_27, l_rem_27 = None, None
        for sd in [2027, 2028, 2029]:
            Mr, _ = build_shared_haar_rotated_matrix(E_gt_lex, E_zett_lex, seed=sd)
            Mrem, _ = build_targeted_subspace_mediation(E_gt_lex, E_zett_lex, U_const_lex, mode="remove_U", seed=sd)
            Mkp, _ = build_targeted_subspace_mediation(E_gt_lex, E_zett_lex, U_const_lex, mode="keep_U_only", seed=sd)
            er = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, lex_ids, E_orig_dev, W_orig_dev, Mr, None, eos_l, pad_id, device, locked_feedback_only=True)
            erm = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, lex_ids, E_orig_dev, W_orig_dev, Mrem, None, eos_l, pad_id, device, locked_feedback_only=True)
            ek = eval_locked_or_full_gsm8k(mod_l3, tok_l3, p_gsm, g_gsm, lex_ids, E_orig_dev, W_orig_dev, Mkp, None, eos_l, pad_id, device, locked_feedback_only=True)
            l_rot_accs.append(er["acc_pct"])
            l_rem_accs.append(erm["acc_pct"])
            l_keep_accs.append(ek["acc_pct"])
            if sd == 2027:
                l_rot_27, l_rem_27 = er["hits"], erm["hits"]

        print(
            f"  [EXP] ZeTT Lexical (k={U_const_lex.shape[1]}, cos={cos_lex:.3f}): Raw={ev_l_raw['acc_pct']}% | "
            f"Rot3s={np.mean(l_rot_accs):.1f}% | RemU_const={np.mean(l_rem_accs):.1f}% | KeepU_const={np.mean(l_keep_accs):.1f}% | "
            f"ZeroOracle ProjL0={ev_l_projL0['acc_pct']}%",
            flush=True,
        )
        results["lexical_zett"] = {
            "n_lex_ids": len(lex_ids),
            "rank_U_const": int(U_const_lex.shape[1]),
            "word_mode_used": best_wm,
            "cos_Ein_raw": round(cos_lex, 4),
            "zett_raw": strip_hits(ev_l_raw),
            "zett_projL0_16": strip_hits(ev_l_projL0),
            "zett_rot_3s_mean_pct": round(float(np.mean(l_rot_accs)), 2),
            "zett_rot_3s_accs": l_rot_accs,
            "zett_rem_Uconst_3s_mean_pct": round(float(np.mean(l_rem_accs)), 2),
            "zett_rem_Uconst_3s_accs": l_rem_accs,
            "zett_keep_Uconst_3s_mean_pct": round(float(np.mean(l_keep_accs)), 2),
            "zett_keep_Uconst_3s_accs": l_keep_accs,
            "mcnemar_rot27_vs_raw": _paired_mcnemar_exact(l_rot_27, ev_l_raw["hits"]),
            "mcnemar_remU_vs_raw": _paired_mcnemar_exact(l_rem_27, ev_l_raw["hits"]),
            "mcnemar_projL0_vs_raw": _paired_mcnemar_exact(ev_l_projL0["hits"], ev_l_raw["hits"]),
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        _save(results)

    # -------------------------------------------------------------------------
    # Part 4: Real Cross-Tokenizer Llama-3.1-8B -> Qwen2.5Tok
    #         (Forward GSM8K Early Stopping & Forward High-Exposure MGSM-zh)
    # -------------------------------------------------------------------------
    if not results.get("cross_tok_qwen25tok", {}).get("_done"):
        print("\n=== Part 4: Real Cross-Tokenizer Llama-3.1-8B -> Qwen2.5Tok via Official ZeTT ===", flush=True)
        t0 = time.time()
        tok_q25 = AutoTokenizer.from_pretrained(resolve_model_id("Qwen/Qwen2.5-7B-Instruct"), local_files_only=LOCAL_FILES_ONLY)
        Vq = len(tok_q25)

        # Map shared vs unshared Qwen2.5Tok tokens
        l3_surf_to_id: Dict[str, int] = {}
        for tid in range(Vlim):
            s = decode_piece_surface_fixed(tok_l3, tid)
            if s and s not in l3_surf_to_id:
                l3_surf_to_id[s] = tid

        shared_q_ids = {}
        unshared_q_ids = []
        unshared_q_seqs = []
        for qid in range(Vq):
            s = decode_piece_surface_fixed(tok_q25, qid)
            if s and s in l3_surf_to_id:
                shared_q_ids[qid] = l3_surf_to_id[s]
            else:
                unshared_q_ids.append(qid)
                if s:
                    seq = tok_l3.encode(s, add_special_tokens=False)
                else:
                    seq = [hn_pad]
                unshared_q_seqs.append(seq if seq else [hn_pad])

        print(f"  [ZeTT-CrossTok] Qwen2.5Tok V={Vq}: shared={len(shared_q_ids)}, unshared={len(unshared_q_ids)}", flush=True)
        E_unsh_zett, W_unsh_zett = predict_zett_rows(hypernet, source_embs_gpu, unshared_q_seqs, maxlen, hn_pad, device, batch_size=512)
        # Free hypernet & 8192-dim source_embs from GPU BEFORE building 152k transplanted model (prevents OOM!)
        del hypernet, source_embs_gpu
        clear_mem()
        wu_unsh_stats = norm_stats(W_unsh_zett, base_W_med)
        ein_unsh_stats = norm_stats(E_unsh_zett, base_E_med)
        print(f"  [ZeTT-CrossTok] ZeTT unshared Qwen2.5Tok W_U norm stats: {wu_unsh_stats}", flush=True)

        # Build transplanted [Vq, 4096] embedding & lm_head matrices (float32 -> bfloat16 on GPU)
        E_trans = torch.zeros((Vq, E_base_cpu.shape[1]), dtype=torch.float32)
        W_trans = torch.zeros((Vq, W_base_cpu.shape[1]), dtype=torch.float32)
        for qid, btid in shared_q_ids.items():
            E_trans[qid] = E_base_cpu[btid]
            W_trans[qid] = W_base_cpu[btid]
        for idx, qid in enumerate(unshared_q_ids):
            E_trans[qid] = E_unsh_zett[idx]
            W_trans[qid] = W_unsh_zett[idx]

        # Resize Llama-3.1 embeddings cleanly for strict-donor evaluation!
        unshared_set = set(unshared_q_ids)
        # EOS mapping for Qwen2.5Tok using Llama-3.1's EOS behavior (end-of-text / newline stop)
        q_eos_set = set()
        for e in eos_l:
            es = decode_piece_surface_fixed(tok_l3, e)
            if es:
                qids = tok_q25.encode(es, add_special_tokens=False)
                if len(qids) == 1:
                    q_eos_set.add(qids[0])
        if tok_q25.eos_token_id is not None:
            q_eos_set.add(int(tok_q25.eos_token_id))
        q_pad_id = int(tok_q25.pad_token_id) if tok_q25.pad_token_id is not None else int(tok_q25.eos_token_id)

        old_emb_layer = mod_l3.get_input_embeddings()
        old_lm_head = mod_l3.get_output_embeddings()

        new_emb = torch.nn.Embedding(Vq, E_base_cpu.shape[1], device=device, dtype=dtype)
        new_lm = torch.nn.Linear(W_base_cpu.shape[1], Vq, bias=False, device=device, dtype=dtype)
        new_emb.weight.data.copy_(E_trans.to(device=device, dtype=dtype))
        new_lm.weight.data.copy_(W_trans.to(device=device, dtype=dtype))
        mod_l3.set_input_embeddings(new_emb)
        mod_l3.set_output_embeddings(new_lm)

        @torch.no_grad()
        def _eval_transplanted(prompts_str: List[str], golds_str: List[str], max_new: int = 320, bs: int = 125) -> Dict:
            hits = []
            tot_t, unsh_t, unsh_traj = 0, 0, 0
            for s0 in range(0, len(prompts_str), bs):
                pch = prompts_str[s0 : s0 + bs]
                gch = golds_str[s0 : s0 + bs]
                enc = [tok_q25.encode(p, add_special_tokens=False) for p in pch]
                # Prepend Llama-3 BOS if mapped, else raw
                B = len(enc)
                ml = max(len(x) for x in enc)
                inp = torch.full((B, ml), q_pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(enc):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                out = mod_l3(input_ids=inp, attention_mask=msk, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1)
                gens = [[] for _ in range(B)]
                done = [False] * B
                for bi in range(B):
                    t = int(nxt[bi].item())
                    if t in q_eos_set:
                        done[bi] = True
                    else:
                        gens[bi].append(t)
                cm = msk
                for _ in range(max_new - 1):
                    if all(done):
                        break
                    cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    out = mod_l3(input_ids=nxt.unsqueeze(1), attention_mask=cm, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1, :].argmax(dim=-1)
                    for bi in range(B):
                        if not done[bi]:
                            t = int(nxt[bi].item())
                            if t in q_eos_set:
                                done[bi] = True
                            else:
                                gens[bi].append(t)
                for bi, gids in enumerate(gens):
                    tot_t += len(gids)
                    hu = sum(1 for t in gids if t in unshared_set)
                    unsh_t += hu
                    if hu > 0:
                        unsh_traj += 1
                    txt = tok_q25.decode(gids, skip_special_tokens=True)
                    pr = extract_pred_num(txt)
                    hits.append(1 if (pr and norm_num(pr) == gch[bi]) else 0)
            return {
                "n": len(hits),
                "acc_pct": round(float(np.mean(hits) * 100.0), 2),
                "hits": hits,
                "unshared_tok_emit_pct": round(100.0 * unsh_t / max(1, tot_t), 3),
                "unshared_traj_emit_pct": round(100.0 * unsh_traj / max(1, len(hits)), 2),
            }

        # Forward Strict-Donor GSM8K (n=250)
        ev_fwd_gsm = _eval_transplanted(p_gsm, g_gsm, max_new=320, bs=50)
        print(f"  [ZeTT-CrossTok] Forward Strict-Donor ZeTT GSM8K: acc={ev_fwd_gsm['acc_pct']}% | unsh_tok={ev_fwd_gsm['unshared_tok_emit_pct']}% | unsh_traj={ev_fwd_gsm['unshared_traj_emit_pct']}%", flush=True)

        # Forward High-Exposure Chinese MGSM-zh (n=250)
        #   (i) Strict B=0 (Raw vs NormCap)
        #   (ii) B=1.1k (retaining exact 1,100 Llama-3.1 multi-digit rows, matching Table 8C)
        mgsm_zh_path = LOCAL_BENCH_DIR / "mgsm_zh_250.json"
        if mgsm_zh_path.exists():
            mgsm_zh = json.loads(mgsm_zh_path.read_text(encoding="utf-8"))
        else:
            from datasets import load_dataset
            mgsm_zh = list(load_dataset("juletxara/mgsm", "zh", split="test"))[:250]
        p_zh = [MGSM_ZH_PROMPT_FMT.format(q=it["question"]) for it in mgsm_zh]
        g_zh = [norm_num(str(it["answer_number"])) for it in mgsm_zh]

        ev_zh_raw = _eval_transplanted(p_zh, g_zh, max_new=320, bs=50)
        W_unsh_cap, cap_zh_info = norm_cap_rows(W_unsh_zett, base_W_med)
        W_trans_cap = W_trans.clone()
        for idx, qid in enumerate(unshared_q_ids):
            W_trans_cap[qid] = W_unsh_cap[idx]
        new_lm.weight.data.copy_(W_trans_cap.to(device=device, dtype=dtype))
        ev_zh_cap = _eval_transplanted(p_zh, g_zh, max_new=320, bs=50)

        print(
            f"  [EXP] Forward MGSM-zh B=0 ZeTT: Raw={ev_zh_raw['acc_pct']}% (unsh_tok={ev_zh_raw['unshared_tok_emit_pct']}%, traj={ev_zh_raw['unshared_traj_emit_pct']}%) | "
            f"+NormCap={ev_zh_cap['acc_pct']}% (unsh_tok={ev_zh_cap['unshared_tok_emit_pct']}%, traj={ev_zh_cap['unshared_traj_emit_pct']}%)",
            flush=True,
        )

        # Now B=1.1k: append exact 1,100 Llama-3.1 multi-digit rows onto Qwen2.5Tok so digits do not early-stop,
        # cleanly isolating ZeTT's Chinese Hanzi unshared rows (matching Table 8C).
        V_aug = Vq + len(num_ids)
        E_aug = torch.cat([E_trans, E_base_cpu[num_ids]], dim=0)
        W_aug_raw = torch.cat([W_trans, W_base_cpu[num_ids]], dim=0)
        W_aug_cap = torch.cat([W_trans_cap, W_base_cpu[num_ids]], dim=0)
        # Decode map for augmented IDs >= Vq
        aug_id_to_surf = {Vq + i: decode_piece_surface_fixed(tok_l3, tid) for i, tid in enumerate(num_ids)}

        def _decode_aug(gids: List[int]) -> str:
            parts = []
            buf = []
            for t in gids:
                if t >= Vq:
                    if buf:
                        parts.append(tok_q25.decode(buf, skip_special_tokens=True))
                        buf = []
                    parts.append(aug_id_to_surf[t])
                else:
                    buf.append(t)
            if buf:
                parts.append(tok_q25.decode(buf, skip_special_tokens=True))
            return "".join(parts)

        # Re-encode prompts using Qwen2.5Tok (donor prompt, matching Table 8C)
        aug_emb = torch.nn.Embedding(V_aug, E_base_cpu.shape[1], device=device, dtype=dtype)
        aug_lm = torch.nn.Linear(W_base_cpu.shape[1], V_aug, bias=False, device=device, dtype=dtype)
        aug_emb.weight.data.copy_(E_aug.to(device=device, dtype=dtype))
        aug_lm.weight.data.copy_(W_aug_raw.to(device=device, dtype=dtype))
        mod_l3.set_input_embeddings(aug_emb)
        mod_l3.set_output_embeddings(aug_lm)

        @torch.no_grad()
        def _eval_aug_zh() -> Dict:
            hits, tot_t, unsh_t, unsh_traj = [], 0, 0, 0
            for s0 in range(0, len(p_zh), 50):
                pch = p_zh[s0 : s0 + 50]
                gch = g_zh[s0 : s0 + 50]
                enc = [tok_q25.encode(p, add_special_tokens=False) for p in pch]
                B = len(enc)
                ml = max(len(x) for x in enc)
                inp = torch.full((B, ml), q_pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(enc):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                out = mod_l3(input_ids=inp, attention_mask=msk, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1)
                gens = [[] for _ in range(B)]
                done = [False] * B
                for bi in range(B):
                    t = int(nxt[bi].item())
                    if t in q_eos_set:
                        done[bi] = True
                    else:
                        gens[bi].append(t)
                cm = msk
                for _ in range(319):
                    if all(done):
                        break
                    cm = torch.cat([cm, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    out = mod_l3(input_ids=nxt.unsqueeze(1), attention_mask=cm, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = out.logits[:, -1, :].argmax(dim=-1)
                    for bi in range(B):
                        if not done[bi]:
                            t = int(nxt[bi].item())
                            if t in q_eos_set:
                                done[bi] = True
                            else:
                                gens[bi].append(t)
                for bi, gids in enumerate(gens):
                    tot_t += len(gids)
                    hu = sum(1 for t in gids if t in unshared_set)
                    unsh_t += hu
                    if hu > 0:
                        unsh_traj += 1
                    txt = _decode_aug(gids)
                    pr = extract_pred_num(txt)
                    hits.append(1 if (pr and norm_num(pr) == gch[bi]) else 0)
            return {
                "n": len(hits),
                "acc_pct": round(float(np.mean(hits) * 100.0), 2),
                "hits": hits,
                "unshared_tok_emit_pct": round(100.0 * unsh_t / max(1, tot_t), 3),
                "unshared_traj_emit_pct": round(100.0 * unsh_traj / max(1, len(hits)), 2),
            }

        ev_zh_b1100_raw = _eval_aug_zh()
        aug_lm.weight.data.copy_(W_aug_cap.to(device=device, dtype=dtype))
        ev_zh_b1100_cap = _eval_aug_zh()
        print(
            f"  [EXP] Forward MGSM-zh B=1.1k ZeTT: Raw={ev_zh_b1100_raw['acc_pct']}% (unsh_tok={ev_zh_b1100_raw['unshared_tok_emit_pct']}%, traj={ev_zh_b1100_raw['unshared_traj_emit_pct']}%) | "
            f"+NormCap={ev_zh_b1100_cap['acc_pct']}% (unsh_tok={ev_zh_b1100_cap['unshared_tok_emit_pct']}%, traj={ev_zh_b1100_cap['unshared_traj_emit_pct']}%)",
            flush=True,
        )

        # Restore original layers
        mod_l3.set_input_embeddings(old_emb_layer)
        mod_l3.set_output_embeddings(old_lm_head)
        del new_emb, new_lm, aug_emb, aug_lm

        results["cross_tok_qwen25tok"] = {
            "n_shared": len(shared_q_ids),
            "n_unshared": len(unshared_q_ids),
            "Ein_unshared_norm_stats": ein_unsh_stats,
            "WU_unshared_norm_stats": wu_unsh_stats,
            "normcap_unshared_audit": cap_zh_info,
            "fwd_strict_donor_gsm8k": strip_hits(ev_fwd_gsm),
            "fwd_mgsm_zh_b0_raw": strip_hits(ev_zh_raw),
            "fwd_mgsm_zh_b0_normcap": strip_hits(ev_zh_cap),
            "fwd_mgsm_zh_b1100_raw": strip_hits(ev_zh_b1100_raw),
            "fwd_mgsm_zh_b1100_normcap": strip_hits(ev_zh_b1100_cap),
            "mcnemar_zh_b1100_cap_vs_raw": _paired_mcnemar_exact(ev_zh_b1100_cap["hits"], ev_zh_b1100_raw["hits"]),
            "elapsed_sec": round(time.time() - t0, 1),
            "_done": True,
        }
        _save(results)

    results["total_elapsed_sec"] = round(time.time() - t0_all, 1)
    _save(results)
    print(f"\n[EXP] ALL DONE in {results['total_elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
