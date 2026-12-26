#!/usr/bin/env python3
"""
Mechanistic Continual Pretraining (CPT) Bridge Suite
================================================================
Mechanistic continual pretraining (CPT) bridge suite:
  "Do the frozen-weight interface failures (output boundary suppression, live
   donor-only exposure gaps, and same-cosine residual orientation penalties)
   vanish immediately under CPT, or do they govern CPT dynamics and leave
   measurable mechanistic scars?"

Matched-vocabulary continual pretraining suites:
  [strict_donor] Full-Parameter Strict-Donor CPT & Three-Interface Scar Tracking (~50m)
          Llama-3.2-3B-Instruct -> Qwen2.5Tok (strict B=0 Anchor Ridge, ALL 3.2B params unfrozen)
          Milestones: 0, 2M, 5M, 10M, 25M, 50M decontaminated tokens.
          Tracks: GSM8K (n=250), Pure 3-digit copy (g50, P(D), CondRank),
          12-digit BPE sawtooth (k=1..11), 3 OOD unseen formats (4-digit,
          decimal, negative), and ARC-Challenge (n=120).

  [warmstart] Same-Cosine Orientation Warm-Start Causality Under Full-Param CPT (~35m)
          Llama-3.2-3B-Instruct fixed-ID B=1.1k Blend-50 (cos=0.70, exact norm,
          Gram r>=0.99999): Natural Blend-50 (19.2%) vs. Shared-Haar Rotated
          Blend-50 (75.7%) under IDENTICAL full-parameter CPT.
          Milestones: 0, 0.5M, 1M, 2M, 5M, 10M tokens.
          Tracks: GSM8K (n=250, paired hits), teacher-forced next-token KL,
          and Layer-0 subspace energy E(U_L0,16).

  [reverse_cpt] Strict-Donor High-Exposure Reverse CPT Initialization Shootout (~2.5-3h)
          Qwen2.5-7B-Instruct -> Llama-3.1Tok (67.6% live donor-only exposure,
          100% IDENTICAL strict B=0 donor vocabulary & output support, embed+top4).
          Fair 3-arm comparison: FVT-Mean vs. Anchor Ridge vs. Random-Donor.
          Milestones: 0, 2M, 5M, 10M, 25M tokens.
          Tracks: GSM8K DonorPrompt & NativePrompt (n=250 each, paired hits),
          MGSM-zh NativePrompt (n=100), and live donor-only emission rate (EmDon%).

Usage:
  Local CPU self-test (no GPU required):
    python3 cpt_bridge.py --smoke-test
  Full GPU run (1x 96 GB GPU, bf16):
    python3 cpt_bridge.py --parts strict_donor warmstart reverse_cpt
"""
from __future__ import annotations

import argparse
import gc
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.eval_harness import LOCAL_BENCH_DIR, load_mgsm_zh_items
from core.experiment_utils import OUT_DIR
from core.model_registry import LOCAL_FILES_ONLY

OUT_JSON = OUT_DIR / "cpt_bridge_results.json"
DEFAULT_CORPUS = os.environ.get("CPT_CORPUS_PATH", str(ROOT.parent / "data" / "cpt_corpus_mixed.jsonl"))


def clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_results(data: Dict, path: Path = OUT_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_results(path: Path = OUT_JSON) -> Dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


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


def build_shared_haar_rotated_matrix(
    E_exact: torch.Tensor,
    M_approx: torch.Tensor,
    seed: int = 2027,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Exact Shared-Haar rotation of unit orthogonal residuals preserving per-token
    cosine, L2 norm, and approximate pairwise Gram matrix (r >= 0.99999).
    Matches Appendix D.2 specification bit-for-bit.
    """
    ex = E_exact.detach().float().cpu()
    ap = M_approx.detach().float().cpu()
    norms = ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    e_hat = ex / norms
    ap_hat = ap / ap.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_t = (ap_hat * e_hat).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    r_raw = ap_hat - cos_t * e_hat
    r_norm = r_raw.norm(dim=-1, keepdim=True)
    r_hat = r_raw / r_norm.clamp_min(1e-12)

    d = ex.shape[1]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn((d, d), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(G)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = (Q * signs.unsqueeze(0)).float()

    u_raw = r_hat @ Q.T
    u_orth = u_raw - (u_raw * e_hat).sum(dim=-1, keepdim=True) * e_hat
    u_hat = u_orth / u_orth.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    sin_t = torch.sqrt((1.0 - cos_t.pow(2)).clamp_min(0.0))
    M_rot = norms * (cos_t * e_hat + sin_t * u_hat)

    # Audit cosine, norm, and Gram Pearson r
    rot_hat = M_rot / M_rot.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_rot = (rot_hat * e_hat).sum(dim=-1, keepdim=True)
    max_cos_err = float((cos_rot - cos_t).abs().max().item())
    max_norm_err = float(((M_rot.norm(dim=-1, keepdim=True) - norms).abs() / norms).max().item())
    G_nat = (r_hat @ r_hat.T).numpy().ravel()
    G_rot = (u_hat @ u_hat.T).numpy().ravel()
    gram_r = float(np.corrcoef(G_nat, G_rot)[0, 1]) if len(G_nat) > 1 else 1.0

    audit = {
        "mean_cos": round(float(cos_t.mean().item()), 5),
        "max_cos_err": round(max_cos_err, 7),
        "max_norm_err": round(max_norm_err, 7),
        "gram_r": round(gram_r, 6),
    }
    return M_rot.to(dtype=E_exact.dtype, device=E_exact.device), audit


def compute_weights_only_U_L0(mod, k: int = 16) -> torch.Tensor:
    """Top-k right singular vectors of stacked Layer-0 projection weights [WQ; WK; WV; Wgate; Wup]."""
    layer0 = mod.model.layers[0]
    mats = []
    for sub in [
        layer0.self_attn.q_proj.weight,
        layer0.self_attn.k_proj.weight,
        layer0.self_attn.v_proj.weight,
        layer0.mlp.gate_proj.weight,
        layer0.mlp.up_proj.weight,
    ]:
        mats.append(sub.detach().float().cpu())
    W_stack = torch.cat(mats, dim=0)
    _, _, Vh = torch.linalg.svd(W_stack, full_matrices=False)
    return Vh[:k].T.contiguous()  # [d, k]


def residual_energy_in_subspace(E_exact: torch.Tensor, M_cur: torch.Tensor, U: torch.Tensor) -> float:
    """Mean fraction of orthogonal residual energy falling inside orthonormal basis U [d, k]."""
    ex = E_exact.detach().float().cpu()
    cu = M_cur.detach().float().cpu()
    e_hat = ex / ex.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c_hat = cu / cu.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_t = (c_hat * e_hat).sum(dim=-1, keepdim=True)
    r = c_hat - cos_t * e_hat
    rn = r.norm(dim=-1, keepdim=True)
    valid = (rn.squeeze(-1) > 1e-6)
    if int(valid.sum().item()) == 0:
        return 0.0
    r_hat = r[valid] / rn[valid]
    proj = r_hat @ U.float().cpu()
    return round(float(proj.pow(2).sum(dim=-1).mean().item()), 5)


def build_cpt_token_stream_generic(
    encode_fn: Callable[[str], List[int]],
    eos_id: int,
    target_tokens: int,
    corpus_jsonl: str = DEFAULT_CORPUS,
) -> Dict:
    """Load pre-staged decontaminated JSONL corpus and tokenize deterministically."""
    corpus_path = Path(corpus_jsonl)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Decontaminated CPT corpus not found at {corpus_path}")
    raw_texts: List[str] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text", "")
            if txt:
                raw_texts.append(txt)
    unique_pass: List[int] = []
    for txt in raw_texts:
        unique_pass.extend(encode_fn(txt))
        unique_pass.append(eos_id)
        if len(unique_pass) >= target_tokens:
            break
    n_unique = len(unique_pass)
    stream = list(unique_pass)
    while len(stream) < target_tokens and unique_pass:
        stream.extend(unique_pass)
    epochs = round(target_tokens / max(1, n_unique), 3)
    src = f"staged_decontam_jsonl(docs={len(raw_texts)},unique_toks={n_unique},epochs={epochs})"
    print(f"  [CPT Stream] target={target_tokens:,} | {src}", flush=True)
    return {
        "tokens": stream[:target_tokens],
        "source": src,
        "unique_tokens": n_unique,
        "epochs": epochs,
    }


def make_digit_copy_and_ood_probes(seed: int = 2027) -> Dict[str, List[Tuple[str, str]]]:
    """
    Deterministic mechanistic probes (zero overlap with GSM8K/CPT):
      - copy_3d:    200 3-digit numbers, prefix s[:2], gold s[2]
      - copy_12d:   100 12-digit numbers for k=1..11 sawtooth
      - ood_4d:     100 4-digit numbers, prefix s[:3], gold s[3]
      - ood_dec:    100 decimals ab.cd, prefix "ab.c", gold "d"
      - ood_neg:    100 negatives -abc, prefix "-ab", gold "c"
    """
    rng = random.Random(seed)
    copy_3d = []
    seen = set()
    while len(copy_3d) < 200:
        n = rng.randint(100, 999)
        if n not in seen:
            seen.add(n)
            s = str(n)
            copy_3d.append((f"Repeat the exact 3-digit number {s}: {s[:2]}", s[2]))

    copy_12d = []
    for _ in range(100):
        s = "".join(str(rng.randint(1 if i == 0 else 0, 9)) for i in range(12))
        copy_12d.append((f"Repeat the exact 12-digit number {s}: ", s))

    ood_4d = []
    for _ in range(100):
        s = str(rng.randint(1000, 9999))
        ood_4d.append((f"Repeat the exact 4-digit number {s}: {s[:3]}", s[3]))

    ood_dec = []
    for _ in range(100):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        s = f"{a}.{b}"
        ood_dec.append((f"Repeat the exact decimal number {s}: {s[:-1]}", s[-1]))

    ood_neg = []
    for _ in range(100):
        a = rng.randint(100, 999)
        s = f"-{a}"
        ood_neg.append((f"Repeat the exact negative number {s}: {s[:-1]}", s[-1]))

    return {
        "copy_3d": copy_3d,
        "copy_12d": copy_12d,
        "ood_4d": ood_4d,
        "ood_dec": ood_dec,
        "ood_neg": ood_neg,
    }


@torch.no_grad()
def eval_single_step_digit_probe(
    mod,
    seqs: List[List[int]],
    gold_digits: List[int],
    sd_map: Dict[int, int],
    pad_id: int,
    device: torch.device,
    bias_beta: float = 13.0,
    bs: int = 100,
) -> Dict:
    """
    Evaluate single-step split-prefix continuation under strict donor vocabulary:
      - greedy_exact_pct: top-1 over full V equals gold digit token
      - cond_rank_pct:    top-1 restricted to digits 0..9 equals gold digit
      - p_digit_mean_pct: mean total probability mass on digits 0..9
      - g50:              median continuation gap max_{v not in D} z_v - max_{d in D} z_d
      - bias_exact_pct:   greedy exact after adding uniform +bias_beta on D
    """
    d_ids = [sd_map[d] for d in range(10)]
    d_t = torch.tensor(d_ids, dtype=torch.long, device=device)
    non_d_mask = torch.ones(mod.get_output_embeddings().weight.shape[0], dtype=torch.bool, device=device)
    non_d_mask[d_t] = False

    exact_ok, cond_ok, bias_ok = [], [], []
    p_digs, gaps = [], []

    for s0 in range(0, len(seqs), bs):
        ch = seqs[s0 : s0 + bs]
        gch = gold_digits[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        logits = mod(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        p_d = probs[:, d_t].sum(dim=-1)
        z_d = logits[:, d_t]
        max_zd = z_d.max(dim=-1).values
        max_non_d = logits[:, non_d_mask].max(dim=-1).values
        gap = max_non_d - max_zd

        top1 = logits.argmax(dim=-1)
        cond_d = z_d.argmax(dim=-1)
        z_biased = logits.clone()
        z_biased[:, d_t] += bias_beta
        top1_b = z_biased.argmax(dim=-1)

        for bi, gd in enumerate(gch):
            gtok = sd_map[gd]
            exact_ok.append(1 if int(top1[bi].item()) == gtok else 0)
            cond_ok.append(1 if int(cond_d[bi].item()) == gd else 0)
            bias_ok.append(1 if int(top1_b[bi].item()) == gtok else 0)
            p_digs.append(float(p_d[bi].item()) * 100.0)
            gaps.append(float(gap[bi].item()))

    return {
        "n": len(gold_digits),
        "greedy_exact_pct": round(float(np.mean(exact_ok) * 100.0), 2),
        "cond_rank_pct": round(float(np.mean(cond_ok) * 100.0), 2),
        "bias_exact_pct": round(float(np.mean(bias_ok) * 100.0), 2),
        "p_digit_mean_pct": round(float(np.mean(p_digs)), 3),
        "g50": round(float(np.median(gaps)), 3),
    }


def score_gsm8k_texts(
    texts: List[str],
    prompts: List[str],
    golds: List[str],
) -> Dict:
    """Self-contained exact GSM8K/MGSM scorer matching core/eval_harness + last-#### strict parsing."""
    from core.eval_harness import extract_pred_num, norm_num

    hits: List[int] = []
    strict_hits: List[int] = []
    ov5 = 0
    shext = 0
    trunc = 0
    for txt, pstr, g in zip(texts, prompts, golds):
        pc = norm_num(extract_pred_num(txt))
        m_sh = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", txt)
        ps = norm_num(m_sh[-1]) if m_sh else ""
        ok_c = 1 if (pc != "" and pc == g) else 0
        ok_s = 1 if (ps != "" and ps == g) else 0
        hits.append(ok_c)
        strict_hits.append(ok_s)

        p_long = set(re.findall(r"\d{5,}", pstr))
        g_long = set(re.findall(r"\d{5,}", txt))
        if len(g_long - p_long) > 0:
            ov5 += 1
        elif not ok_c:
            g_digits = re.sub(r"\D", "", g)
            p_nums = set(re.findall(r"\d{3,4}", pstr))
            g_nums = set(re.findall(r"\d{3,4}", txt)) - p_nums
            if g_digits and any(len(x) > len(g_digits) for x in g_nums):
                shext += 1
            elif ps != "" and len(re.sub(r"\D", "", ps)) < len(g_digits):
                trunc += 1

    n = max(1, len(golds))
    return {
        "n": len(golds),
        "acc_pct": round(100.0 * sum(hits) / n, 2),
        "strict_hash_pct": round(100.0 * sum(strict_hits) / n, 2),
        "ov5_pct": round(100.0 * ov5 / n, 2),
        "shext_pct": round(100.0 * shext / n, 2),
        "trunc_pct": round(100.0 * trunc / n, 2),
        "hits": hits,
        "strict_hits": strict_hits,
    }


@torch.no_grad()
def eval_gsm8k_detailed(
    mod,
    enc_prompts: List[List[int]],
    raw_prompts: List[str],
    golds: List[str],
    decode_fn: Callable[[List[int]], str],
    eos_ids: List[int],
    pad_id: int,
    device: torch.device,
    don_only_set: Optional[Set[int]] = None,
    prompt_embed_table: Optional[torch.Tensor] = None,
    max_new_tokens: int = 384,
    bs: int = 125,
) -> Dict:
    """
    Deterministic greedy GSM8K/MGSM evaluator tracking combined/strict accuracy,
    per-item binary hits, Ov5+/ShExt/Trunc, and live donor-only emission rate.
    When prompt_embed_table is provided, prefills via inputs_embeds=prompt_embed_table[inp]
    (native-prompt prefill protocol) and decodes with mod's live E_in.
    """
    eos_set = set(eos_ids)
    all_texts: List[str] = []
    tot_emitted = 0
    tot_don_only = 0
    n_exposed_traj = 0
    E_live = mod.get_input_embeddings().weight

    for s0 in range(0, len(enc_prompts), bs):
        ch = enc_prompts[s0 : s0 + bs]
        B = len(ch)
        ml = max(len(x) for x in ch)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch):
            inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk[bi, ml - len(x) :] = 1
        if prompt_embed_table is not None:
            out = mod(inputs_embeds=prompt_embed_table[inp], attention_mask=msk, use_cache=True)
        else:
            out = mod(input_ids=inp, attention_mask=msk, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        del out

        gens: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        cur_msk = msk
        for _ in range(max_new_tokens):
            stoks = nxt.tolist()
            all_d = True
            for bi in range(B):
                if not done[bi]:
                    t = stoks[bi]
                    gens[bi].append(t)
                    if t in eos_set:
                        done[bi] = True
                    else:
                        all_d = False
            if all_d:
                break
            cur_msk = torch.cat([cur_msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            if prompt_embed_table is not None:
                out = mod(inputs_embeds=E_live[nxt].unsqueeze(1), attention_mask=cur_msk, past_key_values=past, use_cache=True)
            else:
                out = mod(input_ids=nxt.unsqueeze(1), attention_mask=cur_msk, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            del out
        del past

        for bi in range(B):
            g_ids = gens[bi]
            while g_ids and g_ids[-1] in eos_set:
                g_ids = g_ids[:-1]
            all_texts.append(decode_fn(g_ids))
            tot_emitted += len(g_ids)
            if don_only_set is not None:
                c_do = sum(1 for tid in g_ids if tid in don_only_set)
                tot_don_only += c_do
                if c_do > 0:
                    n_exposed_traj += 1

    res = score_gsm8k_texts(all_texts, raw_prompts, golds)
    res["mean_gen_toks"] = round(tot_emitted / max(1, len(golds)), 1)
    if don_only_set is not None:
        res["exposed_traj_pct"] = round(100.0 * n_exposed_traj / max(1, len(golds)), 2)
        res["emitted_don_only_pct"] = round(100.0 * tot_don_only / max(1, tot_emitted), 3)
        res["total_emitted_toks"] = int(tot_emitted)
    return res


@torch.no_grad()
def eval_teacher_forced_kl(
    mod_cur,
    ref_logits_list: List[torch.Tensor],
    seq_batches: List[Tuple[torch.Tensor, torch.Tensor]],
) -> float:
    """Mean teacher-forced next-token KL(P_ref || P_cur) over fixed GSM8K solution sequences."""
    kl_sum = 0.0
    n_toks = 0
    for (inp, msk), ref_logp in zip(seq_batches, ref_logits_list):
        cur_logits = mod_cur(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
        cur_logp = F.log_softmax(cur_logits, dim=-1)
        ref_p = ref_logp.to(cur_logp.device).exp()
        # KL(P_ref || P_cur) = sum P_ref * (log P_ref - log P_cur)
        kl = (ref_p * (ref_logp.to(cur_logp.device) - cur_logp)).sum(dim=-1)
        valid = msk[:, 1:].float()
        kl_sum += float((kl * valid).sum().item())
        n_toks += int(valid.sum().item())
    return round(kl_sum / max(1, n_toks), 5)


def run_chunked_cpt_loop(
    mod,
    stream: List[int],
    token_checkpoints: List[int],
    eval_cb: Callable[[int, float, float], None],
    device: torch.device,
    lr: float = 2e-5,
    seq_len: int = 1024,
    micro_bs: int = 8,
    grad_accum: int = 8,
    train_mode: str = "full",
) -> Dict:
    """
    Memory-safe chunked LM-head cross-entropy CPT loop (matches cpt_bridge.py).
    Invokes eval_cb(ckpt_tok, mean_loss, elapsed_min) at every token milestone.
    """
    for p in mod.parameters():
        p.requires_grad = False
    mod.get_input_embeddings().weight.requires_grad = True
    mod.get_output_embeddings().weight.requires_grad = True
    if train_mode == "full":
        for p in mod.parameters():
            p.requires_grad = True
    elif train_mode == "embed_plus_top4" and hasattr(mod, "model") and hasattr(mod.model, "layers"):
        for layer in mod.model.layers[-4:]:
            for p in layer.parameters():
                p.requires_grad = True
        if hasattr(mod.model, "norm"):
            for p in mod.model.norm.parameters():
                p.requires_grad = True

    if hasattr(mod, "gradient_checkpointing_enable") and device.type == "cuda":
        if train_mode == "full":
            mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            mod.gradient_checkpointing_disable()

    trainable = [p for p in mod.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, fused=(device.type == "cuda"))

    n_seqs = (len(stream) - 1) // seq_len
    total_opt_steps = max(1, math.ceil(n_seqs / (micro_bs * grad_accum)))
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    sorted_ckpts = sorted(token_checkpoints)
    next_idx = 0
    seen_toks = 0
    step = 0

    def _set_lr(cur_step: int) -> float:
        if cur_step < warmup_steps:
            cur_lr = lr * float(cur_step + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(cur_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    mod.train()
    opt.zero_grad(set_to_none=True)
    running_loss = 0.0
    window_loss = 0.0
    window_micro = 0
    n_micro = 0
    t0 = time.time()

    for s0 in range(0, n_seqs, micro_bs):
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
        flat_h.backward(h_leaf.grad)

        running_loss += loss_sum
        window_loss += loss_sum
        window_micro += 1
        n_micro += 1
        seen_toks += inp.numel()

        if n_micro % grad_accum == 0 or seen_toks >= sorted_ckpts[next_idx]:
            cur_lr = _set_lr(step)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                dt = max(1e-3, time.time() - t0)
                print(
                    f"    [step {step:4d}/{total_opt_steps} | seen={seen_toks/1e6:5.2f}M | lr={cur_lr:.2e} | loss={window_loss/max(1,window_micro):.4f} | {seen_toks/dt:,.0f} tok/s]",
                    flush=True,
                )
                window_loss = 0.0
                window_micro = 0

        if seen_toks >= sorted_ckpts[next_idx]:
            ckpt_tok = sorted_ckpts[next_idx]
            mean_l = round(running_loss / max(1, n_micro), 4)
            elapsed_m = round((time.time() - t0) / 60.0, 2)
            mod.eval()
            eval_cb(ckpt_tok, mean_l, elapsed_m)
            next_idx += 1
            if next_idx >= len(sorted_ckpts):
                break
            mod.train()

    del opt
    clear_mem()
    return {
        "train_mode": train_mode,
        "trainable_params": n_train_params,
        "lr": lr,
        "seq_len": seq_len,
        "eff_batch_tokens": micro_bs * grad_accum * seq_len,
        "total_elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def run_cpu_smoke_test() -> None:
    """Fast local CPU self-test verifying Shared-Haar invariants, scorer, probes, and McNemar."""
    print("[SMOKE-TEST] Verifying Shared-Haar rotation invariants, scorer, probes, and McNemar...", flush=True)
    torch.manual_seed(42)
    E_ex = torch.randn(128, 1024)
    M_ap = 0.7 * E_ex + 0.3 * torch.randn(128, 1024)
    M_rot, audit = build_shared_haar_rotated_matrix(E_ex, M_ap, seed=2027)
    assert audit["max_cos_err"] < 1e-5, f"Bad cos err: {audit}"
    assert audit["max_norm_err"] < 1e-5, f"Bad norm err: {audit}"
    assert audit["gram_r"] > 0.999, f"Bad Gram r: {audit}"
    print(f"  [PASS] Shared-Haar audit (d=1024): {audit}", flush=True)

    U, _, _ = torch.linalg.svd(torch.randn(1024, 16), full_matrices=False)
    en_nat = residual_energy_in_subspace(E_ex, M_ap, U)
    en_rot = residual_energy_in_subspace(E_ex, M_rot, U)
    assert 0.0 <= en_nat <= 1.0 and 0.0 <= en_rot <= 1.0
    print(f"  [PASS] Subspace energy: nat={en_nat}, rot={en_rot}", flush=True)

    probes = make_digit_copy_and_ood_probes(seed=2027)
    assert len(probes["copy_3d"]) == 200 and len(probes["copy_12d"]) == 100
    assert len(probes["ood_4d"]) == 100 and len(probes["ood_dec"]) == 100 and len(probes["ood_neg"]) == 100
    print(f"  [PASS] Probes built: sample 3d={probes['copy_3d'][0]}, dec={probes['ood_dec'][0]}, neg={probes['ood_neg'][0]}", flush=True)

    sc = score_gsm8k_texts(
        ["Step 1. #### 516", "Oops #### 51", "Runaway 123456789"],
        ["Q1", "Q2", "Q3"],
        ["516", "516", "516"],
    )
    assert sc["hits"] == [1, 0, 0] and sc["strict_hits"] == [1, 0, 0]
    assert sc["ov5_pct"] == 33.33 and sc["trunc_pct"] == 33.33
    print(f"  [PASS] GSM8K scorer: {sc}", flush=True)

    mc = _paired_mcnemar_exact([1] * 80 + [0] * 20, [1] * 50 + [0] * 50, n_boot=1000)
    assert abs(mc["diff_pp"] - 30.0) < 1e-6 and mc["wins"] == 30 and mc["losses"] == 0
    print(f"  [PASS] Paired McNemar: {mc}", flush=True)
    print("[SMOKE-TEST] ALL CHECKS PASSED!", flush=True)


def run_gpu_suite(
    parts: Set[str],
    corpus_jsonl: str,
    cpt2_budgets: List[int],
    cpt3_budgets: List[int],
    cpt1_budgets: List[int],
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from core.eval_harness import eval_mcq_loglik, extract_gsm8k_gold, load_arc_eval, norm_num
    from core.initializers import apply_transplant_to_model
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import _get_all_base_eos_ids, decode_piece_surface_fixed
    from core.experiment_utils import build_omp_fixed
    from core.experiment_utils import get_device, load_full_gsm8k_1319
    from core.tokenizer_utils import _build_htok_from_pids
    from core.experiment_utils import GSM_PROMPT_FMT
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import _build_single_digit_map_donor
    from core.tokenizer_utils import _get_exact_shared_donor_ids

    device = get_device()
    dtype = torch.bfloat16
    results = _load_results()
    t_all = time.time()

    gsm_all = load_full_gsm8k_1319()
    p_gsm250 = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm250 = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]
    arc120 = load_arc_eval(n=120, use_hf=True)
    probes = make_digit_copy_and_ood_probes(seed=2027)

    # =========================================================================
    # [strict_donor] FULL-PARAMETER STRICT-DONOR CPT & MECHANISTIC SCAR TRACKING
    #        Llama-3.2-3B-Instruct -> Qwen2.5Tok (0 -> 50M tokens, ALL params)
    # =========================================================================
    if "strict_donor" in parts:
        print("\n=== [strict_donor] FULL-PARAMETER STRICT-DONOR CPT SCAR TRACKING (Llama-3.2-3B -> Qwen2.5Tok) ===", flush=True)
        if results.get("cpt2_full_param_scars", {}).get("_done"):
            print("  [strict_donor] Already completed; skipping.", flush=True)
        else:
            b_name = "meta-llama/Llama-3.2-3B-Instruct"
            d_name = "Qwen/Qwen2.5-7B-Instruct"
            b_mod, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
            mod, off_B = apply_transplant_to_model(b_mod, tm_ridge, device, protected_base_ids=[])
            del b_mod
            clear_mem()
            ht = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, {}, [], off_B)
            sd_d = _build_single_digit_map_donor(d_tok, tm_ridge.donor_vocab_size)
            eos_ids = list(tm_ridge.eos_stop_ids)
            d_pad = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else eos_ids[0]

            # Encode all static probe prompts once
            enc_gsm250 = [ht.encode(p) for p in p_gsm250]
            enc_3d = [ht.encode(p) for p, _ in probes["copy_3d"]]
            g_3d = [int(g) for _, g in probes["copy_3d"]]
            enc_4d = [ht.encode(p) for p, _ in probes["ood_4d"]]
            g_4d = [int(g) for _, g in probes["ood_4d"]]
            enc_dec = [ht.encode(p) for p, _ in probes["ood_dec"]]
            g_dec = [int(g) for _, g in probes["ood_dec"]]
            enc_neg = [ht.encode(p) for p, _ in probes["ood_neg"]]
            g_neg = [int(g) for _, g in probes["ood_neg"]]

            # 12-digit donor-tokenized sawtooth prefixes (k=1..11)
            enc_12d_k = {}
            g_12d_k = {}
            for k in range(1, 12):
                enc_12d_k[k] = [ht.encode(p + s[:k]) for p, s in probes["copy_12d"]]
                g_12d_k[k] = [int(s[k]) for _, s in probes["copy_12d"]]

            def _eval_cpt2_all(tag: str) -> Dict:
                g_res = eval_gsm8k_detailed(
                    mod, enc_gsm250, p_gsm250, g_gsm250, ht.decode, eos_ids, d_pad, device, max_new_tokens=384, bs=125
                )
                c3 = eval_single_step_digit_probe(mod, enc_3d, g_3d, sd_d, d_pad, device)
                o4 = eval_single_step_digit_probe(mod, enc_4d, g_4d, sd_d, d_pad, device)
                od = eval_single_step_digit_probe(mod, enc_dec, g_dec, sd_d, d_pad, device)
                on = eval_single_step_digit_probe(mod, enc_neg, g_neg, sd_d, d_pad, device)
                saw = {}
                for k in range(1, 12):
                    saw[f"k={k}"] = eval_single_step_digit_probe(mod, enc_12d_k[k], g_12d_k[k], sd_d, d_pad, device)
                arc_res = eval_mcq_loglik(mod, arc120, ht.encode, device)
                saw_curve = [saw[f"k={k}"]["greedy_exact_pct"] for k in range(1, 12)]
                print(
                    f"  [strict_donor | {tag:6s}] GSM8K={g_res['acc_pct']:5.1f}% (Str {g_res['strict_hash_pct']:4.1f}%) | "
                    f"3dCopy={c3['greedy_exact_pct']:5.1f}% (g50={c3['g50']:+5.2f}, P(D)={c3['p_digit_mean_pct']:5.1f}%) | "
                    f"OOD 4d/dec/neg={o4['greedy_exact_pct']:.0f}/{od['greedy_exact_pct']:.0f}/{on['greedy_exact_pct']:.0f}% | "
                    f"Saw={saw_curve}",
                    flush=True,
                )
                return {
                    "gsm8k": g_res,
                    "copy_3d": c3,
                    "ood_4d": o4,
                    "ood_dec": od,
                    "ood_neg": on,
                    "sawtooth_12d": saw,
                    "arc_120": arc_res,
                }

            cpt2_out = {"model": b_name, "donor": d_name, "train_mode": "full", "checkpoints": {}}
            mod.eval()
            cpt2_out["checkpoints"]["0"] = {"seen_toks": 0, "train_loss": None, "elapsed_min": 0.0, **_eval_cpt2_all("0M")}
            results["cpt2_full_param_scars"] = cpt2_out
            _save_results(results)

            max_t = max(cpt2_budgets)
            s_info = build_cpt_token_stream_generic(ht.encode, eos_ids[0], max_t + 1025, corpus_jsonl)
            cpt2_out["stream_meta"] = {k: v for k, v in s_info.items() if k != "tokens"}

            def _on_ckpt2(ckpt_tok: int, mean_l: float, el_m: float) -> None:
                lbl = f"{ckpt_tok/1e6:g}M"
                cpt2_out["checkpoints"][str(ckpt_tok)] = {
                    "seen_toks": ckpt_tok,
                    "train_loss": mean_l,
                    "elapsed_min": el_m,
                    **_eval_cpt2_all(lbl),
                }
                results["cpt2_full_param_scars"] = cpt2_out
                _save_results(results)

            train_meta = run_chunked_cpt_loop(
                mod, s_info["tokens"], cpt2_budgets, _on_ckpt2, device,
                lr=2e-5, seq_len=1024, micro_bs=8, grad_accum=8, train_mode="full",
            )
            cpt2_out["train_meta"] = train_meta
            cpt2_out["_done"] = True
            results["cpt2_full_param_scars"] = cpt2_out
            _save_results(results)
            del mod
            clear_mem()

    # =========================================================================
    # [warmstart] SAME-COSINE ORIENTATION WARM-START CAUSALITY UNDER FULL-PARAM CPT
    #        Llama-3.2-3B Fixed-ID B=1.1k Blend-50: Natural vs. Shared-Haar Rot
    #        Identical cos=0.70, norm, Gram r>=0.99999 -> 0..10M tokens
    # =========================================================================
    if "warmstart" in parts:
        print("\n=== [warmstart] SAME-COSINE ORIENTATION WARM-START CAUSALITY UNDER FULL-PARAM CPT (Llama-3.2-3B) ===", flush=True)
        cpt3_out = results.get("cpt3_orientation_warmstart_cpt", {})
        if cpt3_out.get("_done"):
            print("  [warmstart] Already completed; skipping.", flush=True)
        else:
            mname = "meta-llama/Llama-3.2-3B-Instruct"
            mp = resolve_model_id(mname)
            tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
            mod_ref = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
            Vb = mod_ref.get_input_embeddings().weight.shape[0]
            eos_l = _get_all_base_eos_ids(mod_ref, tok, Vb)
            pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
            E_base_cpu = mod_ref.get_input_embeddings().weight.detach().clone().cpu()
            sd_b = _get_single_digit_map(tok, Vb)
            U_L0_16 = compute_weights_only_U_L0(mod_ref, k=16)

            md_num_ids = []
            for tid in range(min(Vb, len(tok))):
                s = decode_piece_surface_fixed(tok, tid)
                if s and s.isascii() and s.isdigit() and 2 <= len(s) <= 3:
                    md_num_ids.append(tid)
            md_num_ids = md_num_ids[:1100]
            E_ex_cpu = E_base_cpu[md_num_ids].clone()

            # Build exact Blend-50 (50% exact + 50% FVT-Mean, renormed to exact norm) under matched 50/50 exact-plus-piece-mean geometry
            M_fvt = torch.empty_like(E_ex_cpu)
            for idx_m, tid in enumerate(md_num_ids):
                s = decode_piece_surface_fixed(tok, tid)
                c_ids = [sd_b[int(c)] for c in s if int(c) in sd_b]
                vm = E_base_cpu[c_ids].float().mean(dim=0) if c_ids else E_ex_cpu[idx_m].float()
                M_fvt[idx_m] = (F.normalize(vm, dim=-1) * E_ex_cpu[idx_m].float().norm()).to(E_ex_cpu.dtype)
            M_b50_nat = (F.normalize(0.5 * E_ex_cpu.float() + 0.5 * M_fvt.float(), dim=-1) * E_ex_cpu.float().norm(dim=-1, keepdim=True)).to(E_ex_cpu.dtype)
            M_b50_rot, rot_audit = build_shared_haar_rotated_matrix(E_ex_cpu, M_b50_nat, seed=2027)
            print(f"  [warmstart setup] n_md={len(md_num_ids)} | rot_audit={rot_audit}", flush=True)

            # Precompute native teacher-forced reference logprobs on 60 GSM8K solutions for KL tracking
            kl_texts = [
                f"{GSM_PROMPT_FMT.format(q=it['question'])} {it['answer']}" for it in gsm_all[250:310]
            ]
            kl_enc = [tok.encode(t, add_special_tokens=True)[:256] for t in kl_texts]
            kl_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
            ref_logp_list: List[torch.Tensor] = []
            with torch.no_grad():
                for s0 in range(0, len(kl_enc), 20):
                    ch = kl_enc[s0 : s0 + 20]
                    ml = max(len(x) for x in ch)
                    inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(ch):
                        inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, : len(x)] = 1
                    rl = mod_ref(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
                    ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
                    kl_batches.append((inp, msk))

            del mod_ref
            clear_mem()

            enc_gsm250 = [tok.encode(p, add_special_tokens=True) for p in p_gsm250]
            max_t3 = max(cpt3_budgets)
            s_info3 = build_cpt_token_stream_generic(
                lambda s: tok.encode(s, add_special_tokens=False), eos_l[0], max_t3 + 1025, corpus_jsonl
            )

            cpt3_out["model"] = mname
            cpt3_out["n_md_tokens"] = len(md_num_ids)
            cpt3_out["rot_audit"] = rot_audit
            cpt3_out["stream_meta"] = {k: v for k, v in s_info3.items() if k != "tokens"}
            arms_out = cpt3_out.get("arms", {})

            for arm_key, M_init_cpu in [("natural_blend50", M_b50_nat), ("shared_rot_blend50", M_b50_rot)]:
                if arms_out.get(arm_key, {}).get("_done"):
                    print(f"  [warmstart] Skipping already-done arm {arm_key}", flush=True)
                    continue
                mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device)
                # Clone tied embedding so W_U stays untouched native at step 0, holding the native output head W_U fixed at step 0
                if mod.get_input_embeddings().weight.data_ptr() == mod.get_output_embeddings().weight.data_ptr():
                    mod.lm_head.weight = torch.nn.Parameter(mod.lm_head.weight.detach().clone())
                    mod.config.tie_word_embeddings = False
                with torch.no_grad():
                    mod.get_input_embeddings().weight[md_num_ids] = M_init_cpu.to(device=device, dtype=dtype)

                arm_rec = {"checkpoints": {}}

                def _eval_cpt3(tag: str) -> Dict:
                    g_res = eval_gsm8k_detailed(
                        mod, enc_gsm250, p_gsm250, g_gsm250, lambda ids: tok.decode(ids, skip_special_tokens=True),
                        eos_l, pad_id, device, max_new_tokens=384, bs=125
                    )
                    tf_kl = eval_teacher_forced_kl(mod, ref_logp_list, kl_batches)
                    cur_md = mod.get_input_embeddings().weight[md_num_ids].detach()
                    e_u16 = residual_energy_in_subspace(E_ex_cpu, cur_md, U_L0_16)
                    cos_now = float(
                        F.cosine_similarity(cur_md.float().cpu(), E_ex_cpu.float(), dim=-1).mean().item()
                    )
                    print(
                        f"  [warmstart {arm_key:18s} | {tag:5s}] GSM8K={g_res['acc_pct']:5.1f}% (Str {g_res['strict_hash_pct']:4.1f}%) | "
                        f"TF_KL={tf_kl:.4f} | E(U_L0,16)={e_u16:.4f} | cos={cos_now:.4f}",
                        flush=True,
                    )
                    return {
                        "gsm8k": g_res,
                        "tf_kl_60": tf_kl,
                        "energy_U_L0_16": e_u16,
                        "mean_cos_to_exact": round(cos_now, 5),
                    }

                mod.eval()
                arm_rec["checkpoints"]["0"] = {"seen_toks": 0, "train_loss": None, "elapsed_min": 0.0, **_eval_cpt3("0M")}
                arms_out[arm_key] = arm_rec
                cpt3_out["arms"] = arms_out
                results["cpt3_orientation_warmstart_cpt"] = cpt3_out
                _save_results(results)

                def _on_ckpt3(ckpt_tok: int, mean_l: float, el_m: float) -> None:
                    lbl = f"{ckpt_tok/1e6:g}M"
                    arm_rec["checkpoints"][str(ckpt_tok)] = {
                        "seen_toks": ckpt_tok,
                        "train_loss": mean_l,
                        "elapsed_min": el_m,
                        **_eval_cpt3(lbl),
                    }
                    arms_out[arm_key] = arm_rec
                    cpt3_out["arms"] = arms_out
                    results["cpt3_orientation_warmstart_cpt"] = cpt3_out
                    _save_results(results)

                t_meta = run_chunked_cpt_loop(
                    mod, s_info3["tokens"], cpt3_budgets, _on_ckpt3, device,
                    lr=2e-5, seq_len=1024, micro_bs=8, grad_accum=8, train_mode="full",
                )
                arm_rec["train_meta"] = t_meta
                arm_rec["_done"] = True
                arms_out[arm_key] = arm_rec
                cpt3_out["arms"] = arms_out
                results["cpt3_orientation_warmstart_cpt"] = cpt3_out
                _save_results(results)
                del mod
                clear_mem()

            # Compute exact paired McNemar Rot vs Nat at every milestone
            mc_by_tok = {}
            for ck in ["0"] + [str(b) for b in sorted(cpt3_budgets)]:
                if ck in arms_out.get("shared_rot_blend50", {}).get("checkpoints", {}) and ck in arms_out.get("natural_blend50", {}).get("checkpoints", {}):
                    h_rot = arms_out["shared_rot_blend50"]["checkpoints"][ck]["gsm8k"]["hits"]
                    h_nat = arms_out["natural_blend50"]["checkpoints"][ck]["gsm8k"]["hits"]
                    mc_by_tok[ck] = _paired_mcnemar_exact(h_rot, h_nat)
            cpt3_out["paired_mcnemar_rot_vs_nat"] = mc_by_tok
            cpt3_out["_done"] = True
            results["cpt3_orientation_warmstart_cpt"] = cpt3_out
            _save_results(results)
            del kl_batches, ref_logp_list
            clear_mem()

    # =========================================================================
    # [reverse_cpt] STRICT-DONOR HIGH-EXPOSURE REVERSE CPT INITIALIZATION SHOOTOUT
    #        Qwen2.5-7B-Instruct -> Llama-3.1Tok (FVT-Mean vs. Anchor Ridge vs. Random)
    #        100% IDENTICAL fixed B=0 donor vocab, output head, and CPT stream!
    # =========================================================================
    if "reverse_cpt" in parts:
        print("\n=== [reverse_cpt] STRICT-DONOR REVERSE HIGH-EXPOSURE CPT SHOOTOUT (Qwen2.5-7B -> Llama-3.1Tok) ===", flush=True)
        cpt1_out = results.get("cpt1_reverse_high_exposure_cpt", {})
        if cpt1_out.get("_done"):
            print("  [reverse_cpt] Already completed; skipping.", flush=True)
        else:
            b_name = "Qwen/Qwen2.5-7B-Instruct"
            d_name = "meta-llama/Llama-3.1-8B-Instruct"

            # Load MGSM-zh (first 100 test items) from local cache or HuggingFace Hub
            mgsm_zh_prompts, mgsm_zh_golds = [], []
            for it in load_mgsm_zh_items(100):
                q_zh = it.get("question", "")
                mgsm_zh_prompts.append(f"问题：{q_zh}\n请逐步解答，并在最后用 '#### <数字>' 给出最终答案。\n解答：")
                mgsm_zh_golds.append(norm_num(str(it.get("answer_number", it.get("answer", "")))))

            # Build shared donor-only ID set & the 3 step-0 E_in initializations on CPU
            b_mod0, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
            Vb = b_mod0.get_input_embeddings().weight.shape[0]
            E_nat_cpu = tm_ridge.E_b_in.detach().clone().cpu()
            exact_shared_dids = _get_exact_shared_donor_ids(tm_ridge, b_tok, d_tok, Vb, decode_piece_surface_fixed)
            mod_tmp, off_B = apply_transplant_to_model(b_mod0, tm_ridge, device, protected_base_ids=[])
            del b_mod0
            clear_mem()
            ht = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, {}, [], off_B)
            sd_d = _build_single_digit_map_donor(d_tok, tm_ridge.donor_vocab_size)
            sd_set = set(sd_d.values())
            eos_ids = list(tm_ridge.eos_stop_ids)
            eos_set = set(eos_ids)
            d_pad = d_tok.pad_token_id if isinstance(d_tok.pad_token_id, int) else eos_ids[0]

            E_ridge_cpu = mod_tmp.get_input_embeddings().weight.detach().clone().cpu()
            W_u_shared_cpu = mod_tmp.get_output_embeddings().weight.detach().clone().cpu()
            del mod_tmp
            clear_mem()

            E_fvt_cpu = E_ridge_cpu.clone()
            don_only_ids: List[int] = []
            for did in range(tm_ridge.donor_vocab_size):
                if did in eos_set or did in sd_set or did in exact_shared_dids:
                    continue
                don_only_ids.append(did)
                s = decode_piece_surface_fixed(d_tok, did)
                if s and "\ufffd" not in s:
                    bids = b_tok.encode(s, add_special_tokens=False)
                    if bids:
                        E_fvt_cpu[did] = E_nat_cpu[bids].float().mean(dim=0).to(E_ridge_cpu.dtype)
            don_only_set = set(don_only_ids)

            gen_r = torch.Generator(device="cpu").manual_seed(2027)
            E_rand_cpu = E_ridge_cpu.clone()
            zr = F.normalize(torch.randn((len(don_only_ids), E_ridge_cpu.shape[1]), generator=gen_r), dim=-1)
            E_rand_cpu[don_only_ids] = (zr * E_ridge_cpu[don_only_ids].float().norm(dim=-1, keepdim=True)).to(E_ridge_cpu.dtype)

            # Build DonorPrompt encodings (standard strict-donor) and NativePrompt encodings
            # (b_tok.encode + live base prompt table updating shared rows).
            enc_don_gsm250 = [ht.encode(p) for p in p_gsm250]
            enc_nat_gsm250 = [b_tok.encode(p, add_special_tokens=True) for p in p_gsm250]
            enc_nat_mgsm = [b_tok.encode(p, add_special_tokens=True) for p in mgsm_zh_prompts] if mgsm_zh_prompts else []
            b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else (b_tok.eos_token_id if isinstance(b_tok.eos_token_id, int) else 0)
            shared_pairs: List[Tuple[int, int]] = []
            for did in exact_shared_dids:
                s = decode_piece_surface_fixed(d_tok, did)
                if s:
                    bids = b_tok.encode(s, add_special_tokens=False)
                    if len(bids) == 1 and bids[0] < E_nat_cpu.shape[0]:
                        shared_pairs.append((bids[0], did))
            sh_b_t = torch.tensor([x[0] for x in shared_pairs], dtype=torch.long, device=device)
            sh_d_t = torch.tensor([x[1] for x in shared_pairs], dtype=torch.long, device=device)
            E_nat_dev = E_nat_cpu.to(device=device, dtype=dtype)

            max_t1 = max(cpt1_budgets)
            s_info1 = build_cpt_token_stream_generic(ht.encode, eos_ids[0], max_t1 + 1025, corpus_jsonl)
            cpt1_out["base"] = b_name
            cpt1_out["donor"] = d_name
            cpt1_out["n_don_only"] = len(don_only_ids)
            cpt1_out["stream_meta"] = {k: v for k, v in s_info1.items() if k != "tokens"}
            arms1 = cpt1_out.get("arms", {})

            # Order FVT-Mean and Anchor Ridge first, followed by Random-Donor.
            for arm_key, E_init_cpu in [
                ("fvt_mean", E_fvt_cpu),
                ("anchor_ridge", E_ridge_cpu),
                ("random_donor", E_rand_cpu),
            ]:
                if arms1.get(arm_key, {}).get("_done"):
                    print(f"  [reverse_cpt] Skipping already-done arm {arm_key}", flush=True)
                    continue
                b_mod_arm, _, _, tm_arm, _ = build_omp_fixed(b_name, d_name, device, dtype)
                mod, _ = apply_transplant_to_model(b_mod_arm, tm_arm, device, protected_base_ids=[])
                del b_mod_arm, tm_arm
                clear_mem()
                with torch.no_grad():
                    mod.get_input_embeddings().weight.copy_(E_init_cpu.to(device=device, dtype=dtype))
                    mod.get_output_embeddings().weight.copy_(W_u_shared_cpu.to(device=device, dtype=dtype))

                arm_rec = {"checkpoints": {}}

                def _eval_cpt1(tag: str) -> Dict:
                    # Refresh shared base rows from live trained E_in so NativePrompt tracks CPT updates cleanly
                    E_nat_live = E_nat_dev.clone()
                    E_nat_live[sh_b_t] = mod.get_input_embeddings().weight.detach()[sh_d_t]
                    g_don = eval_gsm8k_detailed(
                        mod, enc_don_gsm250, p_gsm250, g_gsm250, ht.decode, eos_ids, d_pad, device,
                        don_only_set=don_only_set, max_new_tokens=320, bs=125,
                    )
                    g_nat = eval_gsm8k_detailed(
                        mod, enc_nat_gsm250, p_gsm250, g_gsm250, ht.decode, eos_ids, b_pad, device,
                        don_only_set=don_only_set, prompt_embed_table=E_nat_live, max_new_tokens=320, bs=125,
                    )
                    res_k = {"gsm8k_donor_prompt": g_don, "gsm8k_native_prompt": g_nat}
                    zh_str = ""
                    if enc_nat_mgsm:
                        g_zh = eval_gsm8k_detailed(
                            mod, enc_nat_mgsm, mgsm_zh_prompts, mgsm_zh_golds, ht.decode, eos_ids, b_pad, device,
                            don_only_set=don_only_set, prompt_embed_table=E_nat_live, max_new_tokens=320, bs=100,
                        )
                        res_k["mgsm_zh_100_native_prompt"] = g_zh
                        zh_str = f" | MGSM-zh={g_zh['acc_pct']:5.1f}%"
                    del E_nat_live
                    print(
                        f"  [reverse_cpt {arm_key:12s} | {tag:5s}] DonP={g_don['acc_pct']:5.1f}% (EmDon={g_don['emitted_don_only_pct']:4.1f}%) | "
                        f"NatP={g_nat['acc_pct']:5.1f}% (Exp={g_nat['exposed_traj_pct']:4.1f}%, EmDon={g_nat['emitted_don_only_pct']:4.1f}%){zh_str}",
                        flush=True,
                    )
                    return res_k

                mod.eval()
                arm_rec["checkpoints"]["0"] = {"seen_toks": 0, "train_loss": None, "elapsed_min": 0.0, **_eval_cpt1("0M")}
                arms1[arm_key] = arm_rec
                cpt1_out["arms"] = arms1
                results["cpt1_reverse_high_exposure_cpt"] = cpt1_out
                _save_results(results)

                def _on_ckpt1(ckpt_tok: int, mean_l: float, el_m: float) -> None:
                    lbl = f"{ckpt_tok/1e6:g}M"
                    arm_rec["checkpoints"][str(ckpt_tok)] = {
                        "seen_toks": ckpt_tok,
                        "train_loss": mean_l,
                        "elapsed_min": el_m,
                        **_eval_cpt1(lbl),
                    }
                    arms1[arm_key] = arm_rec
                    cpt1_out["arms"] = arms1
                    results["cpt1_reverse_high_exposure_cpt"] = cpt1_out
                    _save_results(results)

                t_meta = run_chunked_cpt_loop(
                    mod, s_info1["tokens"], cpt1_budgets, _on_ckpt1, device,
                    lr=2e-5, seq_len=1024, micro_bs=8, grad_accum=8, train_mode="embed_plus_top4",
                )
                arm_rec["train_meta"] = t_meta
                arm_rec["_done"] = True
                arms1[arm_key] = arm_rec
                cpt1_out["arms"] = arms1
                results["cpt1_reverse_high_exposure_cpt"] = cpt1_out
                _save_results(results)
                del mod
                clear_mem()

            # Compute exact paired McNemar contrasts at every token milestone
            mc1 = {}
            for ck in ["0"] + [str(b) for b in sorted(cpt1_budgets)]:
                mc1[ck] = {}
                for pmode in ("gsm8k_donor_prompt", "gsm8k_native_prompt"):
                    if all(ck in arms1.get(k, {}).get("checkpoints", {}) for k in ("fvt_mean", "anchor_ridge", "random_donor")):
                        hf = arms1["fvt_mean"]["checkpoints"][ck][pmode]["hits"]
                        hn = arms1["anchor_ridge"]["checkpoints"][ck][pmode]["hits"]
                        hr = arms1["random_donor"]["checkpoints"][ck][pmode]["hits"]
                        mc1[ck][f"{pmode}__fvt_vs_anchor_ridge"] = _paired_mcnemar_exact(hf, hn)
                        mc1[ck][f"{pmode}__rand_vs_anchor_ridge"] = _paired_mcnemar_exact(hr, hn)
                        mc1[ck][f"{pmode}__fvt_vs_rand"] = _paired_mcnemar_exact(hf, hr)
            cpt1_out["paired_mcnemar"] = mc1
            cpt1_out["_done"] = True
            results["cpt1_reverse_high_exposure_cpt"] = cpt1_out
            _save_results(results)

    results["total_elapsed_min"] = round((time.time() - t_all) / 60.0, 2)
    _save_results(results)
    print(f"\n[DONE] Saved -> {OUT_JSON} ({results['total_elapsed_min']} min)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="Run local CPU unit & math self-tests")
    ap.add_argument(
        "--parts",
        nargs="+",
        default=["strict_donor", "warmstart", "reverse_cpt"],
        choices=["strict_donor", "warmstart", "reverse_cpt"],
    )
    ap.add_argument("--corpus", type=str, default=DEFAULT_CORPUS)
    ap.add_argument("--strict-donor-budgets", type=int, nargs="+", default=[2_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000])
    ap.add_argument("--warmstart-budgets", type=int, nargs="+", default=[500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000])
    ap.add_argument("--reverse-budgets", type=int, nargs="+", default=[2_000_000, 5_000_000, 10_000_000, 25_000_000])
    args = ap.parse_args()

    if args.smoke_test:
        run_cpu_smoke_test()
        return
    run_gpu_suite(set(args.parts), args.corpus, args.strict_donor_budgets, args.warmstart_budgets, args.reverse_budgets)


if __name__ == "__main__":
    main()
