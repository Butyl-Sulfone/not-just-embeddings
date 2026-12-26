#!/usr/bin/env python3
"""
Second-Model Protective Constituent-Subspace (U_const) Causal Mediation
================================================================================
Replicates protective U_const causal mediation (previously shown only on
Qwen2.5-7B Chinese Hanzi, k=1,491) on a second model family and second language:
  - Llama-3.1-8B-Instruct, 1,100 English compositional lexical tokens
    harvested strictly from disjoint GSM8K [250:550] (0% overlap with evaluated [0:250]),
    under locked-exposure feedback-only swap (exact base prompt embeddings, swapped
    feedback E_in, frozen exact W_U; bs=125, max_new_tokens=320, 3 seeds: 2027/2028/2029).
  - Exact matched per-token cosine and L2 norm (<1e-4) across all 8 conditions:
      full_shared_rot, remove_U_const (k=rank), keep_U_const_only,
      remove_U_L0_16, keep_U_L0_16_only, remove_U_emb_64,
      remove_U_rand_16 (16d placebo), remove_U_rand_k (exact dim-matched k placebo).
  - Reports end-to-end GSM8K accuracy (3 seeds), feedback-aligned Target-Position TF-KL
    over 40 native trajectories, exact paired two-sided McNemar p-values, and
    10,000-draw paired bootstrap 95% CIs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer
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
    compute_weights_only_U_emb,
    make_random_orthonormal_basis,
)
from normcap_dial_and_projdigit import _build_orthonormal_basis_from_rows

OUT_JSON = OUT_DIR / "second_model_protective_mediation_results.json"


def _save(res: Dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_JSON)


def _paired_bootstrap_ci(hits_a: List[int], hits_b: List[int], n_boot: int = 10000, seed: int = 2027) -> Dict[str, float]:
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
    }


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    seeds = [2027, 2028, 2029]
    bs_e = 125

    results: Dict = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    gsm_all = load_full_gsm8k_1319()
    p_gsm = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all[:250]]
    g_gsm = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all[:250]]

    tag = "llama31_en_lex_fb"
    mname = "meta-llama/Llama-3.1-8B-Instruct"
    print("=" * 78, flush=True)
    print(f"PROTECTIVE MEDIATION: {tag} ({mname}, GSM8K [0:250], bs={bs_e}, feedback-only)", flush=True)
    print("=" * 78, flush=True)

    mp = resolve_model_id(mname)
    tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
    mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
    Vb = mod.get_input_embeddings().weight.shape[0]
    Vlim = min(Vb, len(tok))
    eos_l = _get_all_base_eos_ids(mod, tok, Vb)
    eos_set = set(eos_l)
    pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
    E_base_cpu = mod.get_input_embeddings().weight.detach().float().cpu().clone()
    E_orig_dev = mod.get_input_embeddings().weight.detach().clone()
    d_dim = E_base_cpu.shape[1]

    # Disjoint lexical ID selection strictly from GSM8K [250:550] (zero overlap with [0:250])
    num_set = {
        tid for tid in range(Vlim)
        if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
    }
    cnt = Counter()
    for it in gsm_all[250:550]:
        for tid in tok.encode(it["question"] + "\n" + it["answer"], add_special_tokens=False):
            if tid < Vlim and tid not in eos_set and tid not in num_set:
                if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                    cnt[tid] += 1
    lex_ids = [tid for tid, _ in cnt.most_common(1100)]
    lex_set = set(lex_ids)
    if len(lex_ids) < 1100:
        for tid in range(Vlim):
            if len(lex_ids) >= 1100:
                break
            if tid in eos_set or tid in num_set or tid in lex_set:
                continue
            if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                lex_ids.append(tid)
                lex_set.add(tid)
    assert len(lex_ids) == 1100 and len(lex_set & num_set) == 0

    # Char-level constituent averaging (Table 9B / 10C protocol)
    char_to_id: Dict[str, int] = {}
    for code in range(32, 127):
        enc_c = tok.encode(chr(code), add_special_tokens=False)
        if enc_c:
            char_to_id[chr(code)] = enc_c[0]

    E_ex = E_base_cpu[lex_ids].clone()
    M_nat = torch.empty_like(E_ex)
    const_used: Set[int] = set()
    for ii, tid in enumerate(lex_ids):
        s = decode_piece_surface_fixed(tok, tid)
        cids = [char_to_id[ch] for ch in s if ch in char_to_id]
        const_used.update(cids)
        vm = E_base_cpu[cids].mean(dim=0) if cids else E_ex[ii]
        M_nat[ii] = F.normalize(vm, dim=-1) * E_ex[ii].norm()

    U_const = _build_orthonormal_basis_from_rows(E_base_cpu[sorted(const_used)])
    k_const = int(U_const.shape[1])
    U_L0 = compute_weights_only_U_L0_any(mod, k=16)
    U_emb = compute_weights_only_U_emb(E_base_cpu, set(lex_ids), k=64, seed=123)
    U_rand16 = make_random_orthonormal_basis(d_dim, k=16, seed=999)
    U_randk = make_random_orthonormal_basis(d_dim, k=k_const, seed=999)

    enc_p = [tok.encode(p, add_special_tokens=True) for p in p_gsm]
    tgt_t = torch.tensor(lex_ids, dtype=torch.long, device=device)

    # Exact native baseline (bs=125)
    nat_eval = eval_gsm8k_detailed(
        mod, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
        eos_l, pad_id, device, max_new_tokens=320, bs=bs_e,
    )

    # 40 native trajectories for feedback-aligned target-position teacher-forced KL
    kl_seqs: List[Tuple[List[int], int]] = []  # (full_ids, prompt_len)
    with torch.no_grad():
        ch40 = enc_p[:40]
        ml = max(len(x) for x in ch40)
        inp40 = torch.full((len(ch40), ml), pad_id, dtype=torch.long, device=device)
        msk40 = torch.zeros((len(ch40), ml), dtype=torch.long, device=device)
        for bi, x in enumerate(ch40):
            inp40[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            msk40[bi, ml - len(x) :] = 1
        out40 = mod.generate(
            input_ids=inp40,
            attention_mask=msk40,
            max_new_tokens=220,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_l,
        )
        for bi, x in enumerate(ch40):
            gen_ids = out40[bi, ml:].tolist()
            trimmed = []
            for g_id in gen_ids:
                trimmed.append(g_id)
                if g_id in eos_l:
                    break
            full = (x + trimmed)[:384]
            kl_seqs.append((full, len(x)))
        del inp40, msk40, out40

    kl_batches = []
    ref_logp_list = []
    tgt_masks = []
    fb_pos_masks = []
    with torch.no_grad():
        for s0 in range(0, len(kl_seqs), 20):
            ch = kl_seqs[s0 : s0 + 20]
            ml = max(len(x) for x, _ in ch)
            inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
            tm_b = torch.zeros((len(ch), ml - 1), dtype=torch.bool, device=device)
            fb_b = torch.zeros((len(ch), ml), dtype=torch.bool, device=device)
            for bi, (x, plen) in enumerate(ch):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, : len(x)] = 1
                fb_b[bi, plen : len(x)] = True
                for pos in range(plen, len(x) - 1):
                    if x[pos] in lex_set:
                        tm_b[bi, pos] = True
            rl = mod(inputs_embeds=E_orig_dev[inp], attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
            ref_logp_list.append(F.log_softmax(rl, dim=-1).cpu())
            kl_batches.append((inp, msk))
            tgt_masks.append(tm_b)
            fb_pos_masks.append(fb_b)

    total_kl_positions = int(sum(int(m.sum().item()) for m in tgt_masks))
    print(f"  [KL Reference] 40 native traces, feedback target positions={total_kl_positions}", flush=True)

    @torch.no_grad()
    def _eval_fb_mat(M_cpu: torch.Tensor) -> Tuple[float, List[int], float]:
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
        mod.get_input_embeddings().weight[tgt_t] = M_cpu.to(device=device, dtype=dtype)
        E_live = mod.get_input_embeddings().weight
        ev = eval_gsm8k_detailed(
            mod, enc_p, p_gsm, g_gsm, lambda ids: tok.decode(ids, skip_special_tokens=True),
            eos_l, pad_id, device,
            prompt_embed_table=E_orig_dev,
            max_new_tokens=320, bs=bs_e,
        )
        kl_sum, kl_cnt = 0.0, 0
        for (inp, msk), rlp_c, tm_b, fb_b in zip(kl_batches, ref_logp_list, tgt_masks, fb_pos_masks):
            if int(tm_b.sum().item()) == 0:
                continue
            emb = torch.where(fb_b.unsqueeze(-1), E_live[inp], E_orig_dev[inp])
            rlp = rlp_c.to(device)
            lg = mod(inputs_embeds=emb, attention_mask=msk, use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            kl = (rlp.exp() * (rlp - lp)).sum(dim=-1)
            kl_sum += float(kl[tm_b].sum().item())
            kl_cnt += int(tm_b.sum().item())
            del emb, rlp, lg, lp
        return ev["acc_pct"], ev["hits"], round(kl_sum / max(1, kl_cnt), 5)

    cos_nat = float(F.cosine_similarity(M_nat, E_ex, dim=-1).mean().item())
    el0_nat = residual_energy_in_subspace(E_ex, M_nat, U_L0)
    eemb_nat = residual_energy_in_subspace(E_ex, M_nat, U_emb)
    econst_nat = residual_energy_in_subspace(E_ex, M_nat, U_const)

    nat_acc, nat_hits, nat_kl = _eval_fb_mat(M_nat)
    print(
        f"  [{tag}] Exact={nat_eval['acc_pct']:.1f}% | Natural={nat_acc:.1f}% (KL={nat_kl:.4f}, cos={cos_nat:.4f}, "
        f"E_L0={el0_nat:.3f}, E_emb={eemb_nat:.3f}, E_const(k={k_const})={econst_nat:.4f})",
        flush=True,
    )

    entry = results.get(tag, {})
    conds = entry.get("conditions", {})

    cond_specs = [
        ("full_shared_rot", None, "rot"),
        ("remove_U_const", U_const, "remove_U"),
        ("keep_U_const_only", U_const, "keep_U_only"),
        ("remove_U_rand_k", U_randk, "remove_U"),
        ("remove_U_rand_16", U_rand16, "remove_U"),
        ("remove_U_L0_16", U_L0, "remove_U"),
        ("keep_U_L0_16_only", U_L0, "keep_U_only"),
        ("remove_U_emb_64", U_emb, "remove_U"),
    ]

    hits_cache: Dict[str, List[int]] = {}
    for cname, U_cur, cmode in cond_specs:
        if cname in conds and conds[cname].get("_done"):
            print(f"  [{tag} | {cname:18s}] Skipping (cached)", flush=True)
            continue
        t_c = time.time()
        accs, kls, audits, hits_list = [], [], [], []
        for sd in seeds:
            if cmode == "rot":
                M_c, aud = build_shared_haar_rotated_matrix(E_ex, M_nat, seed=sd)
            else:
                M_c, aud = build_targeted_subspace_mediation(E_ex, M_nat, U_cur, mode=cmode, seed=sd)
            a, h, klv = _eval_fb_mat(M_c)
            accs.append(a)
            kls.append(klv)
            audits.append(aud)
            hits_list.append(h)
        hits_cache[cname] = hits_list[0]
        mc0 = _paired_mcnemar_exact(hits_list[0], nat_hits)
        bci = _paired_bootstrap_ci(hits_list[0], nat_hits)
        conds[cname] = {
            "mean_acc_pct": round(float(np.mean(accs)), 2),
            "std_acc_pct": round(float(np.std(accs)), 2),
            "per_seed_acc_pct": accs,
            "mean_tgt_kl": round(float(np.mean(kls)), 5),
            "per_seed_tgt_kl": kls,
            "diff_vs_nat_pp": round(float(np.mean(accs)) - nat_acc, 2),
            "mcnemar_s2027_vs_nat": mc0,
            "bootstrap_s2027_vs_nat": bci,
            "audit_s2027": audits[0],
            "s2027_hits": hits_list[0],
            "elapsed_sec": round(time.time() - t_c, 1),
            "_done": True,
        }
        print(
            f"  [{tag} | {cname:18s}] Acc={np.mean(accs):5.1f}%+-{np.std(accs):.1f} ({np.mean(accs)-nat_acc:+5.1f}pp, "
            f"s2027 p={mc0.get('mcnemar_p', -1):.2e}, mc={mc0}, CI=[{bci['ci95_lo_pp']:+.1f},{bci['ci95_hi_pp']:+.1f}]) "
            f"| TgtKL={np.mean(kls):.4f} (Nat {nat_kl:.4f}) | {time.time()-t_c:.0f}s",
            flush=True,
        )
        # Incremental atomic save after every condition
        entry = {
            "model": mname,
            "protocol": "locked_exposure_feedback_only_fvt_mean",
            "lex_selection_slice": "GSM8K [250:550] (zero overlap with evaluated [0:250])",
            "eval_slice": "GSM8K [0:250]",
            "bs": bs_e,
            "max_new_tokens": 320,
            "n_tokens": len(lex_ids),
            "n_const_chars": len(const_used),
            "U_const_rank": k_const,
            "d_dim": d_dim,
            "kl_ref_positions": total_kl_positions,
            "exact_acc_pct": nat_eval["acc_pct"],
            "natural_acc_pct": nat_acc,
            "natural_tgt_kl": nat_kl,
            "natural_cos": round(cos_nat, 4),
            "natural_E_U_L0_16": el0_nat,
            "natural_E_U_emb_64": eemb_nat,
            "natural_E_U_const": econst_nat,
            "natural_hits": nat_hits,
            "conditions": conds,
            "elapsed_sec": round(time.time() - t_start, 1),
            "_done": False,
        }
        results[tag] = entry
        _save(results)

    # Extra direct head-to-head paired McNemar: remove_U_const vs remove_U_rand_k (s2027)
    if "remove_U_const" in conds and "remove_U_rand_k" in conds:
        h_uc = conds["remove_U_const"]["s2027_hits"]
        h_rk = conds["remove_U_rand_k"]["s2027_hits"]
        entry["mcnemar_rem_Uconst_vs_rem_Urandk_s2027"] = _paired_mcnemar_exact(h_uc, h_rk)
        entry["bootstrap_rem_Uconst_vs_rem_Urandk_s2027"] = _paired_bootstrap_ci(h_uc, h_rk)
        print(
            f"  [HEAD-TO-HEAD Rem-U_const vs Rem-U_rand({k_const}) s2027]: "
            f"{entry['mcnemar_rem_Uconst_vs_rem_Urandk_s2027']} | {entry['bootstrap_rem_Uconst_vs_rem_Urandk_s2027']}",
            flush=True,
        )

    # Restore exact weights
    with torch.no_grad():
        mod.get_input_embeddings().weight.copy_(E_orig_dev)
    entry["_done"] = True
    entry["elapsed_sec"] = round(time.time() - t_start, 1)
    results[tag] = entry
    _save(results)
    print(f"\nDONE! Saved to {OUT_JSON} in {entry['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
