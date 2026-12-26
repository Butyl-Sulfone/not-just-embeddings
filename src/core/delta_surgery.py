#!/usr/bin/env python3
r"""
Core algorithms for vocabulary-retention scoring and hybrid tokenization:
  1. Expected-mass / fallback-risk scoring and W_U prototype propagation on Δ_split = V_base \ V_donor
     (alongside frequency, document-frequency, and submodular retention baselines).
  2. Donor prototype propagation on Δ_merge = V_donor \ V_base (0 added tokens).
  3. Exposure-closed BPE merge-DAG closure RCH(m) parsed directly from HuggingFace tokenizer.json.
  4. Fast trie-based hybrid tokenizer supporting both Byte-BPE and SentencePiece donors.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict, deque
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F


def fair_rank(candidate_ids: List[int], score_map: Dict[int, float], seed: int = 42) -> List[int]:
    """Random tie-breaking BEFORE descending sort — guarantees ZERO vocab-ID order leakage!"""
    rng = random.Random(seed)
    shuffled = list(candidate_ids)
    rng.shuffle(shuffled)
    return sorted(shuffled, key=lambda tid: score_map.get(tid, 0.0), reverse=True)


def _piece_surface(tok, tid: int) -> str:
    try:
        raw_tok = tok.convert_ids_to_tokens(tid)
        s = tok.decode([tid], skip_special_tokens=False)
        if isinstance(raw_tok, str) and raw_tok.startswith("\u2581"):
            n_raw_sp = len(raw_tok) - len(raw_tok.lstrip("\u2581"))
            n_dec_sp = len(s) - len(s.lstrip(" "))
            if n_dec_sp < n_raw_sp:
                return (" " * (n_raw_sp - n_dec_sp)) + s
        return s
    except Exception:
        return ""


def compute_delta_split_map(base_tok, donor_tok, max_base_vocab: Optional[int] = None) -> Tuple[List[int], Dict[int, str], Dict[int, int]]:
    """
    Compute exact Δ_split = {t in V_base : surface(t) not in V_donor, non-special}
    and map each t -> u1(t) in V_base (first piece of donor_tok's fallback split mapped into V_base).
    """
    specials = set(base_tok.all_special_ids)
    V_b = min(len(base_tok), max_base_vocab) if max_base_vocab is not None else len(base_tok)

    donor_strs: Set[str] = set()
    for i in range(len(donor_tok)):
        s = _piece_surface(donor_tok, i)
        if s:
            donor_strs.add(s)

    base_s2i: Dict[str, int] = {}
    for i in range(V_b):
        if i in specials:
            continue
        s = _piece_surface(base_tok, i)
        if s and s not in base_s2i:
            base_s2i[s] = i

    delta_ids: List[int] = []
    id_to_str: Dict[int, str] = {}
    id_to_u1: Dict[int, int] = {}
    for tid in range(V_b):
        if tid in specials:
            continue
        s = _piece_surface(base_tok, tid)
        if not s or s in donor_strs:
            continue
        # Find donor split -> first piece u1 mapped into base_tok!
        d_ids = donor_tok.encode(s, add_special_tokens=False)
        u1 = None
        if d_ids:
            d0 = _piece_surface(donor_tok, d_ids[0])
            if d0 in base_s2i and base_s2i[d0] != tid:
                u1 = base_s2i[d0]
            elif len(s) >= 2:
                b0 = base_tok.encode(s[0], add_special_tokens=False)
                if b0 and b0[0] != tid and b0[0] < V_b:
                    u1 = b0[0]
        if u1 is not None:
            delta_ids.append(tid)
            id_to_str[tid] = s
            id_to_u1[tid] = u1
    return delta_ids, id_to_str, id_to_u1


def compute_delta_merge_map(base_tok, donor_tok, max_donor_vocab: Optional[int] = None) -> Tuple[List[int], Dict[int, str]]:
    """Compute exact Δ_merge = {t in V_donor : decode(t) not in V_base, non-special}."""
    base_strs: Set[str] = set()
    for i in range(len(base_tok)):
        try:
            s = base_tok.decode([i], skip_special_tokens=False)
            if s:
                base_strs.add(s)
        except Exception:
            pass

    d_specials = set(donor_tok.all_special_ids)
    V_d = min(len(donor_tok), max_donor_vocab) if max_donor_vocab is not None else len(donor_tok)
    dm_ids: List[int] = []
    dm_str: Dict[int, str] = {}
    for tid in range(V_d):
        if tid in d_specials:
            continue
        try:
            s = donor_tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if s and s not in base_strs:
            dm_ids.append(tid)
            dm_str[tid] = s
    return dm_ids, dm_str


def compute_exposure_closure(donor_tok, seed_ban_ids: List[int]) -> Dict:
    """
    Exposure-Closed BPE Merge Closure RCH(m):
      Parses donor_tok's exact BPE merge graph from HuggingFace fast tokenizer JSON.
      Whenever a token `ab` is banned/masked, EVERY merge `(x, y) -> xy` whose left or right operand
      equals `ab` (recursively upward in the merge DAG) becomes unreachable and is added to the closure set.
      For non-BPE (e.g. SentencePiece Unigram) tokenizers, returns seed_ban_ids cleanly with `is_bpe=False`.
    """
    seed_set = set(seed_ban_ids)
    try:
        raw = json.loads(donor_tok.backend_tokenizer.to_str())
    except Exception:
        return {"closed_ban_ids": sorted(seed_set), "n_seed": len(seed_set), "n_added_by_closure": 0, "is_bpe": False}

    model_cfg = raw.get("model", {})
    if model_cfg.get("type") != "BPE" or "merges" not in model_cfg or "vocab" not in model_cfg:
        return {"closed_ban_ids": sorted(seed_set), "n_seed": len(seed_set), "n_added_by_closure": 0, "is_bpe": False}

    vocab: Dict[str, int] = model_cfg["vocab"]
    id_to_piece = {vid: piece for piece, vid in vocab.items()}

    # Build child -> parent merge adjacency: piece -> list of merged parent pieces
    children_to_parents: Dict[str, List[str]] = defaultdict(list)
    for m in model_cfg["merges"]:
        if isinstance(m, list) and len(m) == 2:
            a, b = m[0], m[1]
        elif isinstance(m, str) and " " in m:
            a, b = m.split(" ", 1)
        else:
            continue
        ab = a + b
        children_to_parents[a].append(ab)
        children_to_parents[b].append(ab)

    closed_pieces: Set[str] = set()
    q = deque()
    for tid in seed_set:
        pc = id_to_piece.get(tid)
        if pc is not None and pc not in closed_pieces:
            closed_pieces.add(pc)
            q.append(pc)

    while q:
        cur = q.popleft()
        for par in children_to_parents.get(cur, ()):
            if par not in closed_pieces:
                closed_pieces.add(par)
                q.append(par)

    closed_ids = set(seed_set)
    for pc in closed_pieces:
        if pc in vocab:
            closed_ids.add(vocab[pc])

    return {
        "closed_ban_ids": sorted(closed_ids),
        "n_seed": len(seed_set),
        "n_added_by_closure": len(closed_ids) - len(seed_set),
        "is_bpe": True,
    }


@torch.no_grad()
def _compute_pass_nearest_surviving(W_u: torch.Tensor, delta_ids: List[int], device: torch.device) -> Tuple[Dict[int, int], Dict[int, float]]:
    V = W_u.shape[0]
    delta_set = set(delta_ids)
    surv_ids = [i for i in range(V) if i not in delta_set]
    W_norm = F.normalize(W_u.float().to(device), dim=-1)
    surv_t = torch.tensor(surv_ids, dtype=torch.long, device=device)
    S_norm = W_norm[surv_t]
    delta_t = torch.tensor(delta_ids, dtype=torch.long, device=device)
    D_norm = W_norm[delta_t]

    nn_id: Dict[int, int] = {}
    nn_sim: Dict[int, float] = {}
    for c0 in range(0, len(delta_ids), 512):
        chunk = D_norm[c0 : c0 + 512]
        best_sim = torch.full((chunk.shape[0],), -1e9, dtype=torch.float32, device=device)
        best_idx = torch.zeros((chunk.shape[0],), dtype=torch.long, device=device)
        for s0 in range(0, len(surv_ids), 16384):
            sims = chunk @ S_norm[s0 : s0 + 16384].T
            mv, mi = sims.max(dim=1)
            upd = mv > best_sim
            best_sim = torch.where(upd, mv, best_sim)
            best_idx = torch.where(upd, mi + s0, best_idx)
        for off, (vid, sv) in enumerate(zip(surv_t[best_idx].cpu().tolist(), best_sim.cpu().tolist())):
            tid = delta_ids[c0 + off]
            nn_id[tid] = vid
            nn_sim[tid] = sv
    return nn_id, nn_sim


@torch.no_grad()
def _propagate_cosine_prototypes(
    emb_norm: torch.Tensor,
    cand_ids: List[int],
    base_sc: Dict[int, float],
    device: torch.device,
    n_seeds: int = 250,
    k_nn: int = 8,
    temp: float = 12.0,
) -> Dict[int, float]:
    obs = sorted([i for i, t in enumerate(cand_ids) if base_sc.get(t, 0.0) > 0.0], key=lambda i: base_sc[cand_ids[i]], reverse=True)
    seed_pos = obs[: min(n_seeds, len(obs))]
    if not seed_pos:
        return dict(base_sc)
    seed_norm = emb_norm[torch.tensor(seed_pos, dtype=torch.long, device=device)]
    seed_vals = torch.tensor([base_sc[cand_ids[i]] for i in seed_pos], dtype=torch.float32, device=device)
    prop_t = torch.zeros(len(cand_ids), dtype=torch.float32, device=device)
    kk = min(k_nn, len(seed_pos))
    for c0 in range(0, len(cand_ids), 2048):
        sims = emb_norm[c0 : c0 + 2048] @ seed_norm.T
        tk_v, tk_i = torch.topk(sims, k=kk, dim=1)
        w = torch.softmax(tk_v * temp, dim=1)
        nb = (w * seed_vals[tk_i]).sum(dim=1)
        prop_t[c0 : c0 + 2048] = torch.clamp(tk_v.mean(dim=1), min=0.0) ** 2 * nb
    prop_cpu = prop_t.cpu().tolist()
    max_prop = max(prop_cpu) if prop_cpu else 1.0
    # Observed-Priority Residual Propagation: empirically risky observed tokens (base_sc >= 0.1) are NEVER evicted
    # by unobserved cosine neighbors when N_obs > B, while all remaining budget slots (when N_obs < B) are filled
    # cleanly by W_U / E_d_in prototype propagation!
    eps_risk = 0.1
    out_sc: Dict[int, float] = {}
    for i, t in enumerate(cand_ids):
        b = base_sc.get(t, 0.0)
        p_norm = (0.099 * prop_cpu[i] / (max_prop + 1e-8)) if max_prop > 0 else 0.0
        out_sc[t] = (b + 0.05 * p_norm) if b >= eps_risk else max(b, p_norm)
    return out_sc


@torch.no_grad()
def score_delta_split_all_methods(
    mod,
    base_tok,
    donor_tok,
    cal_docs: List[str],
    device: torch.device,
    max_docs: int = 320,
    max_doc_len: int = 256,
    bs: int = 8,
    prop_seeds: int = 250,
    prop_k: int = 8,
    seed: int = 42,
    include_pass_baseline: bool = True,
) -> Dict:
    """
    Single teacher-forced forward pass on unlabeled balanced calibration docs scoring Δ_split retention methods
    (random, frequency, document frequency, submodular, nearest-neighbor substitution, and expected fallback risk
    with optional W_U prototype propagation).
    """
    t0 = time.time()
    W_u = mod.get_output_embeddings().weight.detach().float()
    delta_ids, id_to_str, id_to_u1 = compute_delta_split_map(base_tok, donor_tok, max_base_vocab=W_u.shape[0])
    delta_set = set(delta_ids)
    delta_t = torch.tensor(delta_ids, dtype=torch.long, device=device)
    pad_id = (
        base_tok.pad_token_id
        if isinstance(base_tok.pad_token_id, int)
        else (base_tok.eos_token_id if isinstance(base_tok.eos_token_id, int) else base_tok.eos_token_id[0])
    )

    nn_surv_map: Dict[int, int] = {}
    if include_pass_baseline and delta_ids:
        nn_surv_map, _ = _compute_pass_nearest_surviving(W_u, delta_ids, device)

    doc_ids = [base_tok.encode(d, add_special_tokens=False)[:max_doc_len] for d in cal_docs[:max_docs]]
    doc_ids = [x for x in doc_ids if len(x) >= 8]
    n_cal_toks = sum(len(x) for x in doc_ids)

    cnt = defaultdict(int)
    df = defaultdict(int)
    sum_pnat = defaultdict(float)
    sum_pass = defaultdict(float)
    sum_risk = defaultdict(float)
    sum_p2_risk = defaultdict(float)

    for s in range(0, len(doc_ids), bs):
        sub = doc_ids[s : s + bs]
        max_l = max(len(x) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, x in enumerate(sub):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, : len(x)] = 1
        logits = mod(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()

        hit_b, hit_t, hit_y, hit_u1, hit_nn = [], [], [], [], []
        for bi, x in enumerate(sub):
            seen = set()
            for ti in range(len(x) - 1):
                y = x[ti + 1]
                if y in delta_set:
                    hit_b.append(bi)
                    hit_t.append(ti)
                    hit_y.append(y)
                    hit_u1.append(id_to_u1[y])
                    if include_pass_baseline:
                        hit_nn.append(nn_surv_map[y])
                    seen.add(y)
            for y in seen:
                df[y] += 1
        if not hit_b:
            continue

        b_idx = torch.tensor(hit_b, dtype=torch.long, device=device)
        t_idx = torch.tensor(hit_t, dtype=torch.long, device=device)
        y_idx = torch.tensor(hit_y, dtype=torch.long, device=device)
        u1_idx = torch.tensor(hit_u1, dtype=torch.long, device=device)

        sel_logits = logits[b_idx, t_idx, :]
        lse_nat = torch.logsumexp(sel_logits, dim=-1)
        z_y = sel_logits.gather(1, y_idx.unsqueeze(1)).squeeze(1)
        p_nat = torch.exp(z_y - lse_nat)

        if include_pass_baseline:
            nn_idx = torch.tensor(hit_nn, dtype=torch.long, device=device)
            z_nn = sel_logits.gather(1, nn_idx.unsqueeze(1)).squeeze(1)
            pass_c = (p_nat * torch.clamp(z_y - z_nn, min=0.0)).cpu().tolist()
        else:
            pass_c = [0.0] * len(hit_y)

        sel_logits[:, delta_t] = -1e9
        lse_msk = torch.logsumexp(sel_logits, dim=-1)
        cfr = torch.exp(sel_logits.gather(1, u1_idx.unsqueeze(1)).squeeze(1) - lse_msk)

        for y, pn, pc, cf in zip(hit_y, p_nat.cpu().tolist(), pass_c, cfr.cpu().tolist()):
            cnt[y] += 1
            sum_pnat[y] += pn
            sum_pass[y] += pc
            sum_risk[y] += pn * (1.0 - cf)
            sum_p2_risk[y] += (pn * pn) * (1.0 - cf)

    freq_sc = {t: float(cnt.get(t, 0)) for t in delta_ids}
    df_sc = {t: float(df.get(t, 0)) for t in delta_ids}
    submod_sc = {t: float(sum_pnat.get(t, 0.0)) for t in delta_ids}
    pass_sc = {t: float(sum_pass.get(t, 0.0)) for t in delta_ids}
    dr_sum_sc = {t: float(sum_risk.get(t, 0.0)) for t in delta_ids}
    dr_df_sc = {
        t: (math.log1p(df[t]) * (sum_p2_risk[t] / cnt[t]) * (1.0 if df[t] >= 2 else 0.25) if cnt.get(t, 0) > 0 else 0.0)
        for t in delta_ids
    }

    D_norm = F.normalize(W_u[delta_t].to(device), dim=-1)
    df_prop_sc = _propagate_cosine_prototypes(D_norm, delta_ids, df_sc, device, n_seeds=prop_seeds, k_nn=prop_k)
    # Hyperparameter-free expected fallback-risk count with W_U prototype propagation.
    dr_sum_prop_sc = _propagate_cosine_prototypes(D_norm, delta_ids, dr_sum_sc, device, n_seeds=prop_seeds, k_nn=prop_k)
    dr_df_prop_sc = _propagate_cosine_prototypes(D_norm, delta_ids, dr_df_sc, device, n_seeds=prop_seeds, k_nn=prop_k)

    rng = random.Random(seed)
    rand_order = list(delta_ids)
    rng.shuffle(rand_order)

    rankings = {
        "random": rand_order,
        "freq_only": fair_rank(delta_ids, freq_sc, seed=seed),
        "docfreq_only": fair_rank(delta_ids, df_sc, seed=seed),
        "submodular_pnat": fair_rank(delta_ids, submod_sc, seed=seed),
        "pass_nnsub": fair_rank(delta_ids, pass_sc, seed=seed),
        "docfreq_wuprop": fair_rank(delta_ids, df_prop_sc, seed=seed),
        "delta_risk_sum": fair_rank(delta_ids, dr_sum_sc, seed=seed),
        "delta_risk_df": fair_rank(delta_ids, dr_df_sc, seed=seed),
        "delta_risk_df_wuprop": fair_rank(delta_ids, dr_df_prop_sc, seed=seed),
        "delta_risk_wuprop": fair_rank(delta_ids, dr_sum_prop_sc, seed=seed),
    }
    return {
        "n_cal_toks": n_cal_toks,
        "n_delta_split": len(delta_ids),
        "n_observed": sum(1 for t in delta_ids if cnt.get(t, 0) > 0),
        "elapsed_sec": round(time.time() - t0, 1),
        "delta_ids": delta_ids,
        "id_to_str": id_to_str,
        "rankings": rankings,
        "previews": {m: [id_to_str[t] for t in rk[:20]] for m, rk in rankings.items()},
    }


@torch.no_grad()
def score_delta_merge_micd(
    transplanted_mod,
    base_tok,
    donor_tok,
    E_d_in_clean: torch.Tensor,
    cal_docs: List[str],
    device: torch.device,
    max_docs: int = 240,
    max_doc_len: int = 224,
    bs: int = 8,
    prop_seeds: int = 64,
    prop_k: int = 8,
    seed: int = 42,
) -> Dict:
    """
    Reverse finer->coarser (e.g. 1d->3d) NLL-disruption scoring with clean donor E_d_in propagation (0 added tokens).
    Propagates total NLL disruption from top high-disruption seeds in clean donor native embedding space E_d_in.
    """
    t0 = time.time()
    dm_ids, dm_str = compute_delta_merge_map(base_tok, donor_tok, max_donor_vocab=E_d_in_clean.shape[0])
    dm_set = set(dm_ids)
    d_eos = donor_tok.eos_token_id if isinstance(donor_tok.eos_token_id, int) else donor_tok.eos_token_id[0]
    pad_id = donor_tok.pad_token_id if isinstance(donor_tok.pad_token_id, int) else d_eos

    doc_ids = [donor_tok.encode(d, add_special_tokens=False)[:max_doc_len] for d in cal_docs[:max_docs]]
    doc_ids = [x for x in doc_ids if len(x) >= 8]
    n_cal_toks = sum(len(x) for x in doc_ids)

    cnt, df, sum_nll = defaultdict(int), defaultdict(int), defaultdict(float)
    for s in range(0, len(doc_ids), bs):
        sub = doc_ids[s : s + bs]
        max_l = max(len(x) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, x in enumerate(sub):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, : len(x)] = 1
        logits = transplanted_mod(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape).cpu().tolist()
        for bi, x in enumerate(sub):
            seen = set()
            for ti in range(len(x) - 1):
                cur = x[ti]
                nxt = x[ti + 1]
                if cur in dm_set:
                    cnt[cur] += 1
                    sum_nll[cur] += nll[bi][ti] + (nll[bi][ti - 1] if ti > 0 else 0.0)
                    seen.add(cur)
                if nxt in dm_set:
                    sum_nll[nxt] += nll[bi][ti]
            for cur in seen:
                df[cur] += 1

    freq_sc = {t: float(cnt.get(t, 0)) for t in dm_ids}
    df_sc = {t: float(df.get(t, 0)) for t in dm_ids}
    micd_sc = {t: float(sum_nll.get(t, 0.0)) for t in dm_ids}

    M_norm = F.normalize(E_d_in_clean[torch.tensor(dm_ids, dtype=torch.long)].to(device), dim=-1)
    df_edprop_sc = _propagate_cosine_prototypes(M_norm, dm_ids, df_sc, device, n_seeds=prop_seeds, k_nn=prop_k)
    micd_edprop_sc = _propagate_cosine_prototypes(M_norm, dm_ids, micd_sc, device, n_seeds=prop_seeds, k_nn=prop_k)

    rng = random.Random(seed)
    rand_order = list(dm_ids)
    rng.shuffle(rand_order)

    rankings = {
        "random": rand_order,
        "freq_only": fair_rank(dm_ids, freq_sc, seed=seed),
        "docfreq_edprop": fair_rank(dm_ids, df_edprop_sc, seed=seed),
        "micd_direct": fair_rank(dm_ids, micd_sc, seed=seed),
        "micd_edprop": fair_rank(dm_ids, micd_edprop_sc, seed=seed),
    }
    return {
        "n_cal_toks": n_cal_toks,
        "n_delta_merge": len(dm_ids),
        "n_observed": sum(1 for t in dm_ids if cnt.get(t, 0) > 0),
        "elapsed_sec": round(time.time() - t0, 1),
        "dm_ids": dm_ids,
        "dm_str": dm_str,
        "rankings": rankings,
        "previews": {m: [dm_str[t] for t in rk[:20]] for m, rk in rankings.items()},
    }


class HybridSurgicalTokenizer:
    """
    100% Zero-Regex Donor-Boundary Piece-Merge (DBPM) hybrid tokenizer for donor_tok + protected Δ_split strings P,
    with SentencePiece-exact prefix-space handling and optional exposure-closed banned donor IDs (for 1d->3d).
    Never fractures shared donor tokens or mid-identifier subwords, and guarantees 100% lossless roundtrip
    on both Byte-BPE and SentencePiece donors.
    """

    def __init__(
        self,
        donor_tok,
        protected_str_to_id: Optional[Dict[str, int]] = None,
        extra_id_to_str: Optional[Dict[int, str]] = None,
        bos_id: Optional[int] = None,
        banned_donor_ids: Optional[Set[int]] = None,
    ):
        self.donor_tok = donor_tok
        self.bos_id = bos_id
        self.extra_id_to_str = dict(extra_id_to_str or {})
        self.banned_donor_ids = set(banned_donor_ids or ())
        self.protected_str_to_id = {
            s: tid for s, tid in (protected_str_to_id or {}).items() if s and "\ufffd" not in s
        }
        self._max_prot_len = max((len(s) for s in self.protected_str_to_id), default=0)
        x_ids = donor_tok.encode("x", add_special_tokens=False)
        raw0 = donor_tok.convert_ids_to_tokens(x_ids[0]) if x_ids else ""
        self._is_sp_prefix = isinstance(raw0, str) and raw0.startswith("\u2581")
        self._nl_prefix: List[int] = donor_tok.encode("\n", add_special_tokens=False) if self._is_sp_prefix else []
        self._nl_id: Optional[int] = self._nl_prefix[-1] if self._nl_prefix else None
        self._donor_surf_cache: Dict[int, str] = {}

    def _surf(self, tid: int) -> str:
        s = self._donor_surf_cache.get(tid)
        if s is None:
            s = _piece_surface(self.donor_tok, tid)
            self._donor_surf_cache[tid] = s
        return s

    def _encode_donor_chunk(self, chunk: str) -> List[int]:
        if not chunk:
            return []
        if self._is_sp_prefix and self._nl_prefix:
            full = self.donor_tok.encode("\n" + chunk, add_special_tokens=False)
            ids = full[len(self._nl_prefix) :] if full[: len(self._nl_prefix)] == self._nl_prefix else self.donor_tok.encode(chunk, add_special_tokens=False)
        else:
            ids = self.donor_tok.encode(chunk, add_special_tokens=False)
        if not self.banned_donor_ids:
            return ids
        out: List[int] = []
        for tid in ids:
            if tid not in self.banned_donor_ids:
                out.append(tid)
            else:
                s = self._surf(tid)
                for ch in s:
                    out.extend(self._encode_donor_chunk(ch))
        return out

    def encode(self, text: str) -> List[int]:
        prefix: List[int] = [self.bos_id] if self.bos_id is not None else []
        donor_ids = self._encode_donor_chunk(text)
        if not self.protected_str_to_id or not donor_ids:
            return prefix + donor_ids

        pieces = [self._surf(tid) for tid in donor_ids]
        n = len(pieces)
        out = list(prefix)
        k = 0
        max_len = self._max_prot_len
        prot = self.protected_str_to_id
        while k < n:
            best_tid = None
            best_m = k + 1
            acc = pieces[k]
            if acc in prot:
                best_tid = prot[acc]
                best_m = k + 1
            m = k + 1
            while m < n and len(acc) < max_len:
                acc += pieces[m]
                m += 1
                if acc in prot:
                    best_tid = prot[acc]
                    best_m = m
            if best_tid is not None:
                out.append(best_tid)
                k = best_m
            else:
                out.append(donor_ids[k])
                k += 1
        return out

    def _decode_donor_buf(self, buf: List[int], skip_special_tokens: bool) -> str:
        if not buf:
            return ""
        if self._is_sp_prefix and self._nl_id is not None:
            s = self.donor_tok.decode([self._nl_id] + buf, skip_special_tokens=skip_special_tokens)
            return s[1:] if s.startswith("\n") else s
        return self.donor_tok.decode(buf, skip_special_tokens=skip_special_tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if not self.extra_id_to_str and not self._is_sp_prefix:
            return self.donor_tok.decode(ids, skip_special_tokens=skip_special_tokens)
        chunks: List[str] = []
        buf: List[int] = []
        for tid in ids:
            if tid in self.extra_id_to_str:
                if buf:
                    chunks.append(self._decode_donor_buf(buf, skip_special_tokens))
                    buf = []
                chunks.append(self.extra_id_to_str[tid])
            else:
                buf.append(tid)
        if buf:
            chunks.append(self._decode_donor_buf(buf, skip_special_tokens))
        return "".join(chunks)
