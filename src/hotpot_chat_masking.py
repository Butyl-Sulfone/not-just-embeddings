#!/usr/bin/env python3
r"""
Clean Chat-Templated Open-Domain Multi-Hop QA (HotpotQA n=150)
Fixes raw-completion empty-first-newline bug on Phi-4-14B and rambling suffix on Llama-3.1-8B
by using each instruct model's native chat template + stopping on newline only after content starts.
Evaluates:
  1. Controlled Exact-Weight 2x2 (banning >=5-letter pure ASCII alphabetic atoms; retaining all 1-4 char subwords)
  2. Real Cross-Tokenizer Donor Mask (banning >=2-letter alpha atoms in V_Base \ V_Mistral32k, 100% exact retained weights)
  3. Chat-Templated Forced Split-Entity Probe (n_entities >=5-letter native atoms in HotpotQA gold answers)
Across both Llama-3.1-8B-Instruct and Phi-4-14B.
"""
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from core.eval_harness import load_hotpotqa_items
from core.experiment_utils import OUT_DIR
from core.model_registry import LOCAL_FILES_ONLY, resolve_model_id
from core.tokenizer_utils import decode_piece_surface_fixed
from core.tokenizer_utils import _get_all_base_eos_ids
from exact_weight_and_nonmath import (
    HOTPOT_CANDIDATES,
    _bootstrap_mean_diff,
    _paired_mcnemar_exact,
    build_hotpot_gold_context,
    clear_mem,
    compute_squad_em_f1,
    detect_mid_word_truncation_en,
    extract_hotpot_first_line,
    split_surface_greedy_retained,
)

OUT_JSON = OUT_DIR / "hotpot_chat_masking_results.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.time()

    items = load_hotpotqa_items(150)
    golds = [it["answer"].strip() for it in items]
    user_msgs = []
    idx_non_yn_non_num = []
    idx_len5_entity = []
    for i, it in enumerate(items):
        ctx = build_hotpot_gold_context(it)
        q = it["question"].strip()
        a = golds[i]
        msg = (
            "Read the passages and answer the question with ONLY the exact short answer "
            "(a name, phrase, year, yes, or no). Do not include any explanation or extra words.\n\n"
            f"Passages:\n{ctx}\n\n"
            f"Question: {q}"
        )
        user_msgs.append(msg)
        is_yn = a.lower() in ("yes", "no")
        has_dig = any(ch.isdigit() for ch in a)
        if not is_yn and not has_dig:
            idx_non_yn_non_num.append(i)
            if any(len(w) >= 5 and w.isalpha() for w in re.findall(r"[A-Za-z]+", a)):
                idx_len5_entity.append(i)

    # Load Mistral-32k surface set for real cross-tokenizer donor mask
    mistral_path = resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3")
    mistral_tok = AutoTokenizer.from_pretrained(mistral_path, local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs: Set[str] = set()
    for tid in range(len(mistral_tok)):
        s = decode_piece_surface_fixed(mistral_tok, tid)
        if s and "\ufffd" not in s:
            mistral_surfs.add(s)
    del mistral_tok

    out: Dict = {"n_total": len(items), "n_pure_entity": len(idx_non_yn_non_num), "n_len5_entity": len(idx_len5_entity)}

    for mtag, mpath_raw, bs_u in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct", 50),
        ("phi4_14b", "microsoft/phi-4", 25),
    ]:
        tm0 = time.time()
        mp = mpath_raw if Path(mpath_raw).exists() else resolve_model_id(mpath_raw)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
        special_ids = set(tok.all_special_ids)
        ban_alpha5: Set[int] = set()
        ban_real_mistral: Set[int] = set()
        single_alpha_ids: List[int] = []
        single_alpha_map: Dict[str, int] = {}

        for tid, s in surf_map.items():
            if tid in special_ids or not s or "\ufffd" in s or not s.isascii():
                continue
            if len(s) == 1 and s.isalpha():
                single_alpha_ids.append(tid)
                if s not in single_alpha_map:
                    single_alpha_map[s] = tid
            core = s[1:] if s.startswith(" ") else s
            if len(core) >= 5 and core.isalpha():
                ban_alpha5.add(tid)
            if len(core) >= 2 and core.isalpha() and (s not in mistral_surfs):
                ban_real_mistral.add(tid)

        def _build_retained_lookup(ban_set: Set[int]) -> Dict[str, int]:
            ret: Dict[str, int] = {}
            for tid, s in surf_map.items():
                if tid in special_ids or tid in ban_set or not s or "\ufffd" in s or len(s) > 4:
                    continue
                if s not in ret:
                    ret[s] = tid
            return ret

        def _encode_chat_prompt(msg: str) -> List[int]:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return tok.encode(rendered, add_special_tokens=False)

        def _split_prompt_ids_preserving_specials(enc_nat: List[List[int]], ban_set: Set[int]) -> List[List[int]]:
            ret_map = _build_retained_lookup(ban_set)
            def _fb_char(ch: str) -> List[int]:
                if ch in ret_map:
                    return [ret_map[ch]]
                return tok.encode(ch, add_special_tokens=False)
            out_enc = []
            for seq in enc_nat:
                new_seq = []
                for tid in seq:
                    if tid not in special_ids and tid in ban_set:
                        new_seq.extend(split_surface_greedy_retained(surf_map[tid], ret_map, _fb_char, max_piece_len=4))
                    else:
                        new_seq.append(tid)
                out_enc.append(new_seq)
            return out_enc

        def _run_hotpot_gen(enc_in: List[List[int]], ban_t: Optional[torch.Tensor]) -> Dict:
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_in), bs_u):
                ch = enc_in[s0 : s0 + bs_u]
                B = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                with torch.no_grad():
                    op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
                    past = op.past_key_values
                    lg = op.logits[:, -1, :].float()
                    if ban_t is not None:
                        lg[:, ban_t] = -1e9
                    nxt = lg.argmax(dim=-1)
                    del op
                    gs: List[List[int]] = [[] for _ in range(B)]
                    done = [False] * B
                    has_content = [False] * B
                    for stp in range(32):
                        stoks = nxt.tolist()
                        all_d = True
                        for bi in range(B):
                            if not done[bi]:
                                t = stoks[bi]
                                gs[bi].append(t)
                                s_t = surf_map.get(t, "")
                                if t in eos_set:
                                    done[bi] = True
                                elif "\n" in s_t and has_content[bi]:
                                    done[bi] = True
                                else:
                                    if s_t.strip():
                                        has_content[bi] = True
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
            em_hits, tf1s, cf1s, conts, truncs = [], [], [], [], []
            for pr, gd in zip(preds, golds):
                em, tf1, cf1, cont = compute_squad_em_f1(pr, gd)
                em_hits.append(em)
                tf1s.append(tf1)
                cf1s.append(cf1)
                conts.append(cont)
                truncs.append(int(detect_mid_word_truncation_en(pr, gd, min_word_len=5)))

            def _sub(idxs: List[int]) -> Dict:
                return {
                    "n": len(idxs),
                    "em_pct": round(100.0 * float(np.mean([em_hits[i] for i in idxs])), 2),
                    "contains_pct": round(100.0 * float(np.mean([conts[i] for i in idxs])), 2),
                    "token_f1_pct": round(100.0 * float(np.mean([tf1s[i] for i in idxs])), 2),
                    "char_f1_pct": round(100.0 * float(np.mean([cf1s[i] for i in idxs])), 2),
                    "midword_trunc_pct": round(100.0 * float(np.mean([truncs[i] for i in idxs])), 2),
                }

            return {
                "all_150": _sub(list(range(150))),
                "pure_entity_104": _sub(idx_non_yn_non_num),
                "len5_entity_99": _sub(idx_len5_entity),
                "sample_preds": [{"gold": golds[i], "pred": preds[i]} for i in idx_len5_entity[:10]],
                "_em_hits": em_hits,
                "_conts": conts,
                "_tf1s": tf1s,
            }

        enc_nat = [_encode_chat_prompt(m) for m in user_msgs]
        enc_spl_a5 = _split_prompt_ids_preserving_specials(enc_nat, ban_alpha5)
        ban_a5_t = torch.tensor(sorted(ban_alpha5), dtype=torch.long, device=device)

        r_nat = _run_hotpot_gen(enc_nat, None)
        r_inp = _run_hotpot_gen(enc_spl_a5, None)
        r_out = _run_hotpot_gen(enc_nat, ban_a5_t)
        r_bth = _run_hotpot_gen(enc_spl_a5, ban_a5_t)

        print(
            f"  [HotpotChat {mtag:10s} | alpha>=5 (ban={len(ban_alpha5)})]\n"
            f"    All150 EM/F1/Cont: Nat={r_nat['all_150']['em_pct']:5.1f}/{r_nat['all_150']['token_f1_pct']:5.1f}/{r_nat['all_150']['contains_pct']:5.1f}  "
            f"Inp={r_inp['all_150']['em_pct']:5.1f}/{r_inp['all_150']['token_f1_pct']:5.1f}/{r_inp['all_150']['contains_pct']:5.1f}  "
            f"Out={r_out['all_150']['em_pct']:5.1f}/{r_out['all_150']['token_f1_pct']:5.1f}/{r_out['all_150']['contains_pct']:5.1f}  "
            f"Both={r_bth['all_150']['em_pct']:5.1f}/{r_bth['all_150']['token_f1_pct']:5.1f}/{r_bth['all_150']['contains_pct']:5.1f}\n"
            f"    Ent-99  EM/F1/Cont: Nat={r_nat['len5_entity_99']['em_pct']:5.1f}/{r_nat['len5_entity_99']['token_f1_pct']:5.1f}/{r_nat['len5_entity_99']['contains_pct']:5.1f}  "
            f"Inp={r_inp['len5_entity_99']['em_pct']:5.1f}/{r_inp['len5_entity_99']['token_f1_pct']:5.1f}/{r_inp['len5_entity_99']['contains_pct']:5.1f}  "
            f"Out={r_out['len5_entity_99']['em_pct']:5.1f}/{r_out['len5_entity_99']['token_f1_pct']:5.1f}/{r_out['len5_entity_99']['contains_pct']:5.1f}  "
            f"(Trunc: Nat={r_nat['len5_entity_99']['midword_trunc_pct']:.1f}% -> Out={r_out['len5_entity_99']['midword_trunc_pct']:.1f}%)",
            flush=True,
        )

        # Real Cross-Tokenizer Donor Mask (V_Base \ V_Mistral32k)
        enc_spl_m = _split_prompt_ids_preserving_specials(enc_nat, ban_real_mistral)
        ban_m_t = torch.tensor(sorted(ban_real_mistral), dtype=torch.long, device=device)
        rm_inp = _run_hotpot_gen(enc_spl_m, None)
        rm_out = _run_hotpot_gen(enc_nat, ban_m_t)
        rm_bth = _run_hotpot_gen(enc_spl_m, ban_m_t)
        print(
            f"  [HotpotChat {mtag:10s} | Real Mistral32k Mask (ban={len(ban_real_mistral)})]\n"
            f"    All150 EM/F1/Cont: Nat={r_nat['all_150']['em_pct']:5.1f}/{r_nat['all_150']['token_f1_pct']:5.1f}/{r_nat['all_150']['contains_pct']:5.1f}  "
            f"Inp={rm_inp['all_150']['em_pct']:5.1f}/{rm_inp['all_150']['token_f1_pct']:5.1f}/{rm_inp['all_150']['contains_pct']:5.1f}  "
            f"Out={rm_out['all_150']['em_pct']:5.1f}/{rm_out['all_150']['token_f1_pct']:5.1f}/{rm_out['all_150']['contains_pct']:5.1f}  "
            f"Both={rm_bth['all_150']['em_pct']:5.1f}/{rm_bth['all_150']['token_f1_pct']:5.1f}/{rm_bth['all_150']['contains_pct']:5.1f}\n"
            f"    Ent-99  EM/F1/Cont: Nat={r_nat['len5_entity_99']['em_pct']:5.1f}/{r_nat['len5_entity_99']['token_f1_pct']:5.1f}/{r_nat['len5_entity_99']['contains_pct']:5.1f}  "
            f"Inp={rm_inp['len5_entity_99']['em_pct']:5.1f}/{rm_inp['len5_entity_99']['token_f1_pct']:5.1f}/{rm_inp['len5_entity_99']['contains_pct']:5.1f}  "
            f"Out={rm_out['len5_entity_99']['em_pct']:5.1f}/{rm_out['len5_entity_99']['token_f1_pct']:5.1f}/{rm_out['len5_entity_99']['contains_pct']:5.1f}",
            flush=True,
        )

        # Chat-templated Forced Split-Entity Probe (using 1-letter split suffix from native >=5-letter atoms)
        ret_map_a5 = _build_retained_lookup(ban_alpha5)
        alpha_cont_t = torch.tensor(sorted(set(single_alpha_ids)), dtype=torch.long, device=device)
        probe_items = []
        for idx_i in idx_len5_entity:
            ans = golds[idx_i]
            for m_re in re.finditer(r"[A-Za-z]{5,}", ans):
                w = m_re.group(0)
                pre_ans = ans[: m_re.start()]
                w_with_sp = (" " + w) if (m_re.start() > 0 and ans[m_re.start() - 1] == " ") else w
                enc_w = tok.encode(w_with_sp, add_special_tokens=False)
                if len(enc_w) == 1 and enc_w[0] in ban_alpha5 and w[-1] in single_alpha_map:
                    w_prefix_str = w_with_sp[:-1]
                    pre_ids = split_surface_greedy_retained(
                        w_prefix_str, ret_map_a5, lambda c: tok.encode(c, add_special_tokens=False), max_piece_len=4
                    )
                    if tok.decode(pre_ids) == w_prefix_str:
                        pre_tok_ids = tok.encode(pre_ans.rstrip(" ") if w_with_sp.startswith(" ") else pre_ans, add_special_tokens=False) if pre_ans else []
                        base_ids = enc_nat[idx_i] + pre_tok_ids
                        probe_items.append({
                            "idx": idx_i,
                            "word": w,
                            "atom_id": enc_w[0],
                            "base_ids": base_ids,
                            "split_ids": base_ids + pre_ids,
                            "final_id": single_alpha_map[w[-1]],
                        })
                        break

        forced_probe_out = {}
        if probe_items:
            def _last_lg(seqs: List[List[int]]) -> torch.Tensor:
                outs = []
                for s0 in range(0, len(seqs), bs_u):
                    ch = seqs[s0 : s0 + bs_u]
                    ml = max(len(x) for x in ch)
                    inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(ch):
                        inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, ml - len(x) :] = 1
                    with torch.no_grad():
                        outs.append(mod(input_ids=inp, attention_mask=msk).logits[:, -1, :].float())
                return torch.cat(outs, dim=0)

            lg_nat_p = _last_lg([it["base_ids"] for it in probe_items])
            lg_spl_p = _last_lg([it["split_ids"] for it in probe_items])
            lg_spl_p[:, ban_a5_t] = -1e9
            atom_t = torch.tensor([it["atom_id"] for it in probe_items], dtype=torch.long, device=device)
            fin_t = torch.tensor([it["final_id"] for it in probe_items], dtype=torch.long, device=device)
            nat_top1 = float((lg_nat_p.argmax(dim=-1) == atom_t).float().mean().item() * 100.0)
            pr_msk = F.softmax(lg_spl_p, dim=-1)
            p_alpha_char = float(pr_msk[:, alpha_cont_t].sum(dim=-1).mean().item() * 100.0)
            unb_hits = (lg_spl_p.argmax(dim=-1) == fin_t).long().cpu().tolist()
            cond_top1_ids = alpha_cont_t[lg_spl_p[:, alpha_cont_t].argmax(dim=-1)]
            cond_hits = (cond_top1_ids == fin_t).long().cpu().tolist()
            lg_b = lg_spl_p.clone()
            lg_b[:, alpha_cont_t] += 15.0
            bia_hits = (lg_b.argmax(dim=-1) == fin_t).long().cpu().tolist()
            forced_probe_out = {
                "n_entities": len(probe_items),
                "native_atom_top1_pct": round(nat_top1, 2),
                "split_p_single_alpha_pct": round(p_alpha_char, 2),
                "split_cond_top1_pct": round(100.0 * float(np.mean(cond_hits)), 2),
                "split_unbiased_greedy_pct": round(100.0 * float(np.mean(unb_hits)), 2),
                "split_bias15_recovery_pct": round(100.0 * float(np.mean(bia_hits)), 2),
                "mcnemar_bias_vs_unbiased": _paired_mcnemar_exact(bia_hits, unb_hits),
            }
            print(f"  [HotpotChat Forced {mtag} (n={len(probe_items)})] NatTop1={nat_top1:.1f}% P(a)={p_alpha_char:.1f}% Cond={forced_probe_out['split_cond_top1_pct']:.1f}% Unb={forced_probe_out['split_unbiased_greedy_pct']:.1f}% Bias={forced_probe_out['split_bias15_recovery_pct']:.1f}%", flush=True)

        def _strip(r: Dict) -> Dict:
            return {k: v for k, v in r.items() if not k.startswith("_")}

        out[mtag] = {
            "n_banned_alpha5": len(ban_alpha5),
            "n_banned_real_mistral": len(ban_real_mistral),
            "alpha5_2x2": {
                "native": _strip(r_nat),
                "input_only": _strip(r_inp),
                "output_only": _strip(r_out),
                "both_split": _strip(r_bth),
                "mcnemar_all150_em_nat_vs_out": _paired_mcnemar_exact(r_nat["_em_hits"], r_out["_em_hits"]),
                "mcnemar_all150_em_inp_vs_out": _paired_mcnemar_exact(r_inp["_em_hits"], r_out["_em_hits"]),
                "mcnemar_ent99_em_nat_vs_out": _paired_mcnemar_exact([r_nat["_em_hits"][i] for i in idx_len5_entity], [r_out["_em_hits"][i] for i in idx_len5_entity]),
                "mcnemar_ent99_em_inp_vs_out": _paired_mcnemar_exact([r_inp["_em_hits"][i] for i in idx_len5_entity], [r_out["_em_hits"][i] for i in idx_len5_entity]),
                "mcnemar_ent99_cont_nat_vs_out": _paired_mcnemar_exact([r_nat["_conts"][i] for i in idx_len5_entity], [r_out["_conts"][i] for i in idx_len5_entity]),
                "mcnemar_ent99_cont_inp_vs_out": _paired_mcnemar_exact([r_inp["_conts"][i] for i in idx_len5_entity], [r_out["_conts"][i] for i in idx_len5_entity]),
                "boot_ent99_tf1_inp_minus_out": _bootstrap_mean_diff([r_inp["_tf1s"][i] * 100.0 for i in idx_len5_entity], [r_out["_tf1s"][i] * 100.0 for i in idx_len5_entity]),
            },
            "real_mistral32k_2x2": {
                "native": _strip(r_nat),
                "input_only": _strip(rm_inp),
                "output_only": _strip(rm_out),
                "both_split": _strip(rm_bth),
                "mcnemar_all150_em_nat_vs_out": _paired_mcnemar_exact(r_nat["_em_hits"], rm_out["_em_hits"]),
                "mcnemar_all150_em_inp_vs_out": _paired_mcnemar_exact(rm_inp["_em_hits"], rm_out["_em_hits"]),
                "mcnemar_ent99_em_nat_vs_out": _paired_mcnemar_exact([r_nat["_em_hits"][i] for i in idx_len5_entity], [rm_out["_em_hits"][i] for i in idx_len5_entity]),
                "mcnemar_ent99_em_inp_vs_out": _paired_mcnemar_exact([rm_inp["_em_hits"][i] for i in idx_len5_entity], [rm_out["_em_hits"][i] for i in idx_len5_entity]),
                "mcnemar_ent99_cont_inp_vs_out": _paired_mcnemar_exact([rm_inp["_conts"][i] for i in idx_len5_entity], [rm_out["_conts"][i] for i in idx_len5_entity]),
                "boot_ent99_tf1_inp_minus_out": _bootstrap_mean_diff([rm_inp["_tf1s"][i] * 100.0 for i in idx_len5_entity], [rm_out["_tf1s"][i] * 100.0 for i in idx_len5_entity]),
            },
            "forced_split_entity_probe": forced_probe_out,
            "elapsed_sec": round(time.time() - tm0, 1),
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        del mod
        clear_mem()

    print(f"\n[HotpotChat DONE] total={time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
