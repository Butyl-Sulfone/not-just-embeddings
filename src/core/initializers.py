#!/usr/bin/env python3
"""
Canonical vocabulary-transfer embedding initializers:
  1. OMP           (Goddard & Neto, 2025 — Orthogonal Matching Pursuit)
  2. FOCUS         (Dobler & de Melo, EMNLP 2023 — sparsemax over overlapping tokens,
                    initializing E_in and W_U separately)
  3. FVT           (Gee et al., EMNLP 2022 — Fast Vocabulary Transfer: exact copy shared, mean base subtokens)
  4. TokAlignInit  (Li et al., ACL 2025 — 1-to-1 anchor alignment)
  5. MeanInit      (Exact copy shared, global base mean + small isotropic norm match for unshared)

All initializers return a unified TransplantMatrices container and preserve exact BOS/EOS anchoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .model_registry import resolve_model_id


@dataclass
class TransplantMatrices:
    method: str
    new_in: torch.Tensor
    new_out: torch.Tensor
    E_b_in: torch.Tensor
    E_b_out: torch.Tensor
    E_d_in: Optional[torch.Tensor]
    tied_b: bool
    n_shared: int
    n_missing: int
    bos_new_id: Optional[int]
    eos_stop_ids: List[int]
    base_vocab_size: int
    donor_vocab_size: int


def decode_piece_surface(tok, tid: int) -> str:
    """
    Exact surface string for token `tid`, preserving ALL leading spaces on SentencePiece `▁` (U+2581) runs
    (fixes HuggingFace SentencePiece decode([tid]) stripping 1 leading space from single and multi-space pieces
    such as `▁return`, `▁▁▁`, and `▁▁▁▁▁▁▁` on Mistral/Gemma!).
    """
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


def _token_str_map(tok, max_vocab: int) -> Dict[str, int]:
    """
    Exact surface-to-ID map preserving incomplete UTF-8 byte-level BPE fragments via raw byte-piece keys
    so ~700-1,009 exact-shared non-ASCII byte tokens never collide on U+FFFD (`\ufffd`)!
    """
    mp: Dict[str, int] = {}
    lim = min(len(tok), max_vocab)
    for i in range(lim):
        s = decode_piece_surface(tok, i)
        if not s:
            continue
        if "\ufffd" in s:
            raw = tok.convert_ids_to_tokens(i)
            key = f"__RAW_BYTE__:{raw}" if isinstance(raw, str) and raw else ""
        else:
            key = s
        if key and key not in mp:
            mp[key] = i
    return mp


def _sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact Martins & Astudillo (2016) sparsemax projection onto the probability simplex (canonical FOCUS!)."""
    z_sorted, _ = torch.sort(z, descending=True, dim=dim)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    k = k.view(*view_shape)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (1.0 + k * z_sorted) > cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (torch.gather(cumsum, dim, k_z - 1) - 1.0) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


def _resolve_bos_eos(
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    new_in: torch.Tensor,
    new_out: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[int], List[int]]:
    """
    Standardize BOS/EOS handling across all families (Llama-3, OLMo-2, Qwen2.5/3, Mistral, Gemma, DeepSeek):
      - Anchors donor EOS token(s) (and <|endoftext|> if present in Qwen/OLMo) to base EOS embedding.
      - If base model expects a BOS token and donor lacks one, appends 1 exact BOS row at index V_d.
      - Returns deduplicated multi-EOS stop list to prevent EOS argmax-tie infinite loops!
    """
    V_b = E_b_in.shape[0]
    V_d = new_in.shape[0]
    b_bos = base_tok.bos_token_id if isinstance(base_tok.bos_token_id, int) else None
    b_eos_cands = base_tok.eos_token_id if isinstance(base_tok.eos_token_id, list) else [base_tok.eos_token_id]
    b_eos_cands = [x for x in b_eos_cands if isinstance(x, int) and 0 <= x < V_b]
    b_name_low = str(getattr(base_tok, "name_or_path", "")).lower()
    if "qwen" in b_name_low:
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = base_tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and 0 <= tid < V_b and tid != base_tok.unk_token_id:
                b_eos_cands.append(tid)
    b_eos_ids = list(dict.fromkeys(b_eos_cands))

    d_eos_cands = donor_tok.eos_token_id if isinstance(donor_tok.eos_token_id, list) else [donor_tok.eos_token_id]
    d_eos_cands = [x for x in d_eos_cands if isinstance(x, int) and 0 <= x < V_d]
    for cand_tok in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|EOT|>", "</s>", "<eos>"):
        tid = donor_tok.convert_tokens_to_ids(cand_tok)
        if isinstance(tid, int) and 0 <= tid < V_d and tid != donor_tok.unk_token_id:
            d_eos_cands.append(tid)
    d_eos_slots = list(dict.fromkeys(d_eos_cands))

    out_in = new_in.clone()
    out_out = new_out.clone()
    eos_stop_ids: List[int] = []
    for idx, b_eid in enumerate(b_eos_ids):
        if idx < len(d_eos_slots):
            slot = d_eos_slots[idx]
            out_in[slot] = E_b_in[b_eid]
            out_out[slot] = E_b_out[b_eid]
            eos_stop_ids.append(slot)
        else:
            slot = out_in.shape[0]
            out_in = torch.cat([out_in, E_b_in[b_eid : b_eid + 1]], dim=0)
            out_out = torch.cat([out_out, E_b_out[b_eid : b_eid + 1]], dim=0)
            eos_stop_ids.append(slot)

    d_bos = donor_tok.bos_token_id if isinstance(donor_tok.bos_token_id, int) else None
    if b_bos is None:
        bos_new_id = None
    elif d_bos is None:
        bos_new_id = out_in.shape[0]
        out_in = torch.cat([out_in, E_b_in[b_bos : b_bos + 1]], dim=0)
        out_out = torch.cat([out_out, E_b_out[b_bos : b_bos + 1]], dim=0)
    elif d_bos < V_d:
        bos_new_id = d_bos
        out_in[d_bos] = E_b_in[b_bos]
        out_out[d_bos] = E_b_out[b_bos]
    else:
        bos_new_id = None

    return out_in, out_out, bos_new_id, eos_stop_ids


def _load_tok_safe(name: str, local_files_only: bool = False):
    try:
        if "mistral-nemo" in name.lower():
            return AutoTokenizer.from_pretrained(name, local_files_only=local_files_only, fix_mistral_regex=True)
    except TypeError:
        pass
    return AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)


@torch.no_grad()
def _extract_base_and_donor(
    base_name: str,
    donor_name: str,
    dtype: torch.dtype = torch.float16,
    load_donor_weights: bool = True,
    local_files_only: bool = False,
):
    base_name = resolve_model_id(base_name)
    donor_name = resolve_model_id(donor_name)
    base_tok = _load_tok_safe(base_name, local_files_only=local_files_only)
    donor_tok = _load_tok_safe(donor_name, local_files_only=local_files_only)
    base_mod = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype, local_files_only=local_files_only)
    E_b_in = base_mod.get_input_embeddings().weight.detach().float().cpu()
    E_b_out = base_mod.get_output_embeddings().weight.detach().float().cpu()
    tied_b = base_mod.get_input_embeddings().weight.data_ptr() == base_mod.get_output_embeddings().weight.data_ptr()

    E_d_in = None
    if load_donor_weights:
        donor_mod = AutoModelForCausalLM.from_pretrained(donor_name, dtype=dtype, local_files_only=local_files_only)
        E_d_in = donor_mod.get_input_embeddings().weight.detach().float().cpu()
        del donor_mod
    return base_mod, base_tok, donor_tok, E_b_in, E_b_out, E_d_in, tied_b


@torch.no_grad()
def build_omp_matrices(
    base_mod,
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    E_d_in: torch.Tensor,
    tied_b: bool,
    device: torch.device,
    k_omp: int = 16,
) -> TransplantMatrices:
    """Orthogonal Matching Pursuit (Goddard & Neto, 2025; arXiv:2506.06607)."""
    b_map = _token_str_map(base_tok, E_b_in.shape[0])
    d_map = _token_str_map(donor_tok, E_d_in.shape[0])
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    A_d = E_d_in[shared_d_ids]
    A_d_norm = F.normalize(A_d, dim=-1).to(device)
    A_b_in = E_b_in[shared_b_ids]
    A_b_out = E_b_out[shared_b_ids]

    V_d = E_d_in.shape[0]
    new_in = torch.zeros((V_d, E_b_in.shape[1]), dtype=torch.float32)
    new_out = torch.zeros((V_d, E_b_out.shape[1]), dtype=torch.float32)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    shared_d_set = set(shared_d_ids.tolist())
    missing_ids = [i for i in range(V_d) if i not in shared_d_set]
    k_eff = min(k_omp, len(shared_strs))

    for c0 in range(0, len(missing_ids), 512):
        chunk = missing_ids[c0 : c0 + 512]
        Y = E_d_in[chunk].to(device)
        Y_norm = F.normalize(Y, dim=-1)
        sims = Y_norm @ A_d_norm.T
        _, topk_idx = torch.topk(sims, k=k_eff, dim=1)

        # Batched ridge-stabilized least squares in donor space, transferred to base in/out!
        A_sel = A_d[topk_idx.cpu()].to(device)  # [B, k, d_d]
        G = torch.bmm(A_sel, A_sel.transpose(1, 2)) + 1e-4 * torch.eye(k_eff, device=device).unsqueeze(0)
        rhs = torch.bmm(A_sel, Y.unsqueeze(2))  # [B, k, 1]
        coeffs = torch.linalg.solve(G, rhs).squeeze(2).cpu()  # [B, k]

        sel_cpu = topk_idx.cpu()
        rec_in = torch.bmm(coeffs.unsqueeze(1), A_b_in[sel_cpu]).squeeze(1)
        rec_out = torch.bmm(coeffs.unsqueeze(1), A_b_out[sel_cpu]).squeeze(1)
        new_in[chunk] = rec_in
        new_out[chunk] = rec_out

    new_in, new_out, bos_new_id, eos_stop_ids = _resolve_bos_eos(base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out)
    return TransplantMatrices(
        method="omp",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=len(missing_ids),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )


@torch.no_grad()
def build_focus_matrices(
    base_mod,
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    E_d_in: torch.Tensor,
    tied_b: bool,
    device: torch.device,
    top_k: int = 16,
    temperature: float = 10.0,
) -> TransplantMatrices:
    """
    Canonical FOCUS (Dobler & de Melo, EMNLP 2023; arXiv:2305.14481):
      - Exact copy for overlapping tokens (V_base ∩ V_donor).
      - For each unshared donor token t, compute cosine similarities to overlapping tokens in donor auxiliary
        embedding space (E_d_in), apply exact sparsemax over top-k similarities to produce a sparse convex
        combination of overlapping base embeddings (preserving exact embedding norms & avoiding diffuse averaging!).
    """
    b_map = _token_str_map(base_tok, E_b_in.shape[0])
    d_map = _token_str_map(donor_tok, E_d_in.shape[0])
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    A_d_norm = F.normalize(E_d_in[shared_d_ids], dim=-1).to(device)
    A_b_in = E_b_in[shared_b_ids]
    A_b_out = E_b_out[shared_b_ids]

    V_d = E_d_in.shape[0]
    new_in = torch.zeros((V_d, E_b_in.shape[1]), dtype=torch.float32)
    new_out = torch.zeros((V_d, E_b_out.shape[1]), dtype=torch.float32)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    shared_d_set = set(shared_d_ids.tolist())
    missing_ids = [i for i in range(V_d) if i not in shared_d_set]
    k_eff = min(top_k, len(shared_strs))

    for c0 in range(0, len(missing_ids), 512):
        chunk = missing_ids[c0 : c0 + 512]
        Y_norm = F.normalize(E_d_in[chunk].to(device), dim=-1)
        sims = Y_norm @ A_d_norm.T
        tk_v, tk_i = torch.topk(sims, k=k_eff, dim=1)
        weights = _sparsemax(tk_v * temperature, dim=-1).cpu()
        sel_cpu = tk_i.cpu()
        new_in[chunk] = torch.bmm(weights.unsqueeze(1), A_b_in[sel_cpu]).squeeze(1)
        new_out[chunk] = torch.bmm(weights.unsqueeze(1), A_b_out[sel_cpu]).squeeze(1)

    new_in, new_out, bos_new_id, eos_stop_ids = _resolve_bos_eos(base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out)
    return TransplantMatrices(
        method="focus",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=len(missing_ids),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )


@torch.no_grad()
def build_fvt_matrices(
    base_mod,
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    E_d_in: Optional[torch.Tensor],
    tied_b: bool,
    device: torch.device,
) -> TransplantMatrices:
    """
    Fast Vocabulary Transfer (Gee et al., EMNLP 2022):
      - Does NOT require donor model weights!
      - Exact copy for overlapping tokens; mean of base_tok(decode(t)) embeddings for unshared tokens.
    """
    V_d = E_d_in.shape[0] if E_d_in is not None else len(donor_tok)
    b_map = _token_str_map(base_tok, E_b_in.shape[0])
    d_map = _token_str_map(donor_tok, V_d)
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    mean_in = E_b_in.mean(dim=0)
    mean_out = E_b_out.mean(dim=0)
    new_in = mean_in.unsqueeze(0).repeat(V_d, 1)
    new_out = mean_out.unsqueeze(0).repeat(V_d, 1)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    shared_d_set = set(shared_d_ids.tolist())
    missing_ids = [i for i in range(V_d) if i not in shared_d_set]
    for tid in missing_ids:
        try:
            s = donor_tok.decode([tid], skip_special_tokens=False)
            pieces = [p for p in base_tok.encode(s, add_special_tokens=False) if p < E_b_in.shape[0]]
            if pieces:
                new_in[tid] = E_b_in[pieces].mean(dim=0)
                new_out[tid] = E_b_out[pieces].mean(dim=0)
        except Exception:
            pass

    new_in, new_out, bos_new_id, eos_stop_ids = _resolve_bos_eos(base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out)
    return TransplantMatrices(
        method="fvt",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=len(missing_ids),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )


@torch.no_grad()
def build_tokalign_init_matrices(
    base_mod,
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    E_d_in: torch.Tensor,
    tied_b: bool,
    device: torch.device,
) -> TransplantMatrices:
    """
    TokAlign-Init (Li et al., ACL 2025; arXiv:2506.03523):
      - Exact copy for overlapping tokens; for unshared donor tokens, maps each donor token to its
        1-to-1 highest-cosine-similarity pivot anchor in shared donor space (zero dilution / crisp
        single-prototype transfer matching TokAlign's 1-to-1 vocab alignment paradigm).
    """
    b_map = _token_str_map(base_tok, E_b_in.shape[0])
    d_map = _token_str_map(donor_tok, E_d_in.shape[0])
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    A_d_norm = F.normalize(E_d_in[shared_d_ids], dim=-1).to(device)
    A_b_in = E_b_in[shared_b_ids]
    A_b_out = E_b_out[shared_b_ids]

    V_d = E_d_in.shape[0]
    new_in = torch.zeros((V_d, E_b_in.shape[1]), dtype=torch.float32)
    new_out = torch.zeros((V_d, E_b_out.shape[1]), dtype=torch.float32)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    shared_d_set = set(shared_d_ids.tolist())
    missing_ids = [i for i in range(V_d) if i not in shared_d_set]
    for c0 in range(0, len(missing_ids), 1024):
        chunk = missing_ids[c0 : c0 + 1024]
        Y_norm = F.normalize(E_d_in[chunk].to(device), dim=-1)
        best_idx = torch.argmax(Y_norm @ A_d_norm.T, dim=1).cpu()
        new_in[chunk] = A_b_in[best_idx]
        new_out[chunk] = A_b_out[best_idx]

    new_in, new_out, bos_new_id, eos_stop_ids = _resolve_bos_eos(base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out)
    return TransplantMatrices(
        method="tokalign_init",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=len(missing_ids),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )


@torch.no_grad()
def build_mean_matrices(
    base_mod,
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    E_d_in: Optional[torch.Tensor],
    tied_b: bool,
    device: torch.device,
) -> TransplantMatrices:
    """MeanInit baseline: exact copy for shared tokens, base mean embedding for unshared tokens."""
    V_d = E_d_in.shape[0] if E_d_in is not None else len(donor_tok)
    b_map = _token_str_map(base_tok, E_b_in.shape[0])
    d_map = _token_str_map(donor_tok, V_d)
    shared_strs = [s for s in d_map if s in b_map]
    shared_d_ids = torch.tensor([d_map[s] for s in shared_strs], dtype=torch.long)
    shared_b_ids = torch.tensor([b_map[s] for s in shared_strs], dtype=torch.long)

    new_in = E_b_in.mean(dim=0, keepdim=True).repeat(V_d, 1)
    new_out = E_b_out.mean(dim=0, keepdim=True).repeat(V_d, 1)
    new_in[shared_d_ids] = E_b_in[shared_b_ids]
    new_out[shared_d_ids] = E_b_out[shared_b_ids]

    new_in, new_out, bos_new_id, eos_stop_ids = _resolve_bos_eos(base_tok, donor_tok, E_b_in, E_b_out, new_in, new_out)
    return TransplantMatrices(
        method="mean_init",
        new_in=new_in,
        new_out=new_out,
        E_b_in=E_b_in,
        E_b_out=E_b_out,
        E_d_in=E_d_in,
        tied_b=tied_b,
        n_shared=len(shared_strs),
        n_missing=V_d - len(shared_strs),
        bos_new_id=bos_new_id,
        eos_stop_ids=eos_stop_ids,
        base_vocab_size=E_b_in.shape[0],
        donor_vocab_size=V_d,
    )


def build_transplant_matrices(
    method: str,
    base_name: str,
    donor_name: str,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    local_files_only: bool = False,
):
    need_donor_w = method in ("omp", "focus", "tokalign_init")
    base_mod, base_tok, donor_tok, E_b_in, E_b_out, E_d_in, tied_b = _extract_base_and_donor(
        base_name, donor_name, dtype=dtype, load_donor_weights=need_donor_w, local_files_only=local_files_only
    )
    builders = {
        "omp": build_omp_matrices,
        "focus": build_focus_matrices,
        "fvt": build_fvt_matrices,
        "tokalign_init": build_tokalign_init_matrices,
        "mean_init": build_mean_matrices,
    }
    if method not in builders:
        raise ValueError(f"Unknown initializer: {method}. Choose from {list(builders)}")
    tm = builders[method](base_mod, base_tok, donor_tok, E_b_in, E_b_out, E_d_in, tied_b, device)
    return base_mod, base_tok, donor_tok, tm


@torch.no_grad()
def apply_transplant_to_model(
    base_mod,
    tm: TransplantMatrices,
    device: torch.device,
    protected_base_ids: Optional[List[int]] = None,
) -> Tuple[object, int]:
    """
    Resize base_mod to donor vocab (+ BOS if appended) + optional protected_base_ids from Δ_split,
    copying exact native base weights for all protected tokens! Returns (model_on_device, offset_of_protected).
    """
    offset = tm.new_in.shape[0]
    if protected_base_ids:
        cat_in = torch.cat([tm.new_in, tm.E_b_in[protected_base_ids]], dim=0)
        cat_out = torch.cat([tm.new_out, tm.E_b_out[protected_base_ids]], dim=0)
    else:
        cat_in = tm.new_in
        cat_out = tm.new_out

    base_mod = base_mod.cpu()
    base_mod.resize_token_embeddings(cat_in.shape[0])
    base_mod.get_input_embeddings().weight.data.copy_(cat_in.to(base_mod.dtype))
    if not tm.tied_b:
        base_mod.get_output_embeddings().weight.data.copy_(cat_out.to(base_mod.dtype))
    base_mod = base_mod.to(device).eval()
    return base_mod, offset
