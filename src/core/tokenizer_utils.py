"""Tokenizer surface decoding, shared-vocabulary mapping, and single-digit utilities."""
from __future__ import annotations

import gc
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch


def clear_mem():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def decode_piece_surface_fixed(tok, tid: int) -> str:
    """Exact surface string preserving ALL leading spaces on SentencePiece `▁` runs (fixes ▁▁▁ -> 3 spaces!)."""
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


_SP_BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _token_str_map_fixed(tok, max_vocab: int) -> Dict[str, int]:
    """Exact surface map preserving multi-space SentencePiece, raw UTF-8 byte fragments,
    and deferring SentencePiece <0x..> byte-fallback duplicates to Pass 2 so real character tokens ('0'..'9', '▁', '=', etc.)
    win over unused byte fallbacks while newline (<0x0A>) is still preserved. Bit-for-bit invariant on all BPE tokenizers."""
    mp: Dict[str, int] = {}
    lim = min(len(tok), max_vocab)
    for pass_i in (0, 1):
        for i in range(lim):
            raw = tok.convert_ids_to_tokens(i)
            is_bf = isinstance(raw, str) and bool(_SP_BYTE_FALLBACK_RE.match(raw))
            if (pass_i == 0 and is_bf) or (pass_i == 1 and not is_bf):
                continue
            s = decode_piece_surface_fixed(tok, i)
            if not s:
                continue
            if "\ufffd" in s:
                key = f"__RAW_BYTE__:{raw}" if isinstance(raw, str) and raw else ""
            else:
                key = s
            if key and key not in mp:
                mp[key] = i
    return mp


def _get_all_base_eos_ids(base_mod, base_tok, V_b: int) -> List[int]:
    cands: List[int] = []
    te = base_tok.eos_token_id
    if isinstance(te, list):
        cands.extend(x for x in te if isinstance(x, int))
    elif isinstance(te, int):
        cands.append(te)
    gc_eos = getattr(getattr(base_mod, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, list):
        cands.extend(x for x in gc_eos if isinstance(x, int))
    elif isinstance(gc_eos, int):
        cands.append(gc_eos)
    # Also ensure Qwen <|endoftext|> is included if distinct
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"):
        tid = base_tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and 0 <= tid < V_b and tid != base_tok.unk_token_id:
            if tok_str in ("<|im_end|>", "<|endoftext|>") and "qwen" in str(getattr(base_tok, "name_or_path", "")).lower():
                cands.append(tid)
    return list(dict.fromkeys([x for x in cands if 0 <= x < V_b]))


def _resolve_bos_eos_fixed(
    base_mod,
    base_tok,
    donor_tok,
    E_b_in: torch.Tensor,
    E_b_out: torch.Tensor,
    new_in: torch.Tensor,
    new_out: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[int], List[int], Dict[int, str]]:
    V_b = E_b_in.shape[0]
    V_d = new_in.shape[0]
    out_in = new_in.clone()
    out_out = new_out.clone()
    extra_special_dec: Dict[int, str] = {}

    b_eos_ids = _get_all_base_eos_ids(base_mod, base_tok, V_b)
    d_map_sp = _token_str_map_fixed(donor_tok, V_d)
    # Collect distinct donor EOS/EOT slots in priority order
    d_eos_cands: List[int] = []
    de = donor_tok.eos_token_id
    if isinstance(de, list):
        d_eos_cands.extend(x for x in de if isinstance(x, int))
    elif isinstance(de, int):
        d_eos_cands.append(de)
    for tok_str in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "<|EOT|>", "</s>", "<eos>"):
        tid = donor_tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and 0 <= tid < V_d and tid != donor_tok.unk_token_id:
            d_eos_cands.append(tid)
    d_eos_slots = list(dict.fromkeys([x for x in d_eos_cands if 0 <= x < V_d]))

    eos_stop_ids: List[int] = []
    used_slots: Set[int] = set()
    b_eos_to_slot: Dict[int, int] = {}
    # Anchor each base EOS 1-to-1: FIRST reuse exact shared donor surface slot (prevents argmax tie-break
    # onto unstopped shared <|endoftext|> like OLMo-2 100257 <-> Qwen2.5 151643!), else take next donor EOS slot.
    for b_eid in b_eos_ids:
        b_surf = decode_piece_surface_fixed(base_tok, b_eid)
        shared_slot = d_map_sp.get(b_surf, None) if b_surf else None
        if isinstance(shared_slot, int) and 0 <= shared_slot < V_d and shared_slot not in used_slots:
            slot = shared_slot
            out_in[slot] = E_b_in[b_eid]
            out_out[slot] = E_b_out[b_eid]
        else:
            avail = [s for s in d_eos_slots if s not in used_slots]
            if avail:
                slot = avail[0]
                out_in[slot] = E_b_in[b_eid]
                out_out[slot] = E_b_out[b_eid]
            else:
                slot = out_in.shape[0]
                out_in = torch.cat([out_in, E_b_in[b_eid : b_eid + 1]], dim=0)
                out_out = torch.cat([out_out, E_b_out[b_eid : b_eid + 1]], dim=0)
                extra_special_dec[slot] = ""
        used_slots.add(slot)
        b_eos_to_slot[b_eid] = slot
        eos_stop_ids.append(slot)

    # Never inject BOS if base_tok does not prepend b_bos on encode(add_special_tokens=True).
    # Catches OLMo-2 (bos=100257 == eos=100257, add_bos_token=False) in addition to bos=None models (Qwen2.5/Qwen3).
    b_bos = base_tok.bos_token_id if isinstance(base_tok.bos_token_id, int) else None
    d_bos = donor_tok.bos_token_id if isinstance(donor_tok.bos_token_id, int) else None
    _e1 = base_tok.encode("Question: 2 + 2 =", add_special_tokens=True)
    _e0 = base_tok.encode("Question: 2 + 2 =", add_special_tokens=False)
    base_prepends_bos = (b_bos is not None and len(_e1) > len(_e0) and _e1[0] == b_bos)
    if not base_prepends_bos:
        bos_new_id = None
    elif b_bos in b_eos_to_slot:
        bos_new_id = b_eos_to_slot[b_bos]
    elif d_bos is None:
        bos_new_id = out_in.shape[0]
        out_in = torch.cat([out_in, E_b_in[b_bos : b_bos + 1]], dim=0)
        out_out = torch.cat([out_out, E_b_out[b_bos : b_bos + 1]], dim=0)
        extra_special_dec[bos_new_id] = ""
    elif d_bos < V_d:
        bos_new_id = d_bos
        out_in[d_bos] = E_b_in[b_bos]
        out_out[d_bos] = E_b_out[b_bos]
    else:
        bos_new_id = None

    print(
        f"  [BOS/EOS Fixed] b_bos={b_bos} d_bos={d_bos} -> bos_new={bos_new_id} | "
        f"b_eos={b_eos_ids} -> eos_stop={eos_stop_ids} (V_d={V_d} -> {out_in.shape[0]})",
        flush=True,
    )
    return out_in, out_out, bos_new_id, eos_stop_ids, extra_special_dec


def _is_sp_prefix_tokenizer(tok) -> bool:
    ids = tok.encode("x", add_special_tokens=False)
    if not ids:
        return False
    raw0 = tok.convert_ids_to_tokens(ids[0])
    return isinstance(raw0, str) and raw0.startswith("\u2581")


class HybridSurgicalTokenizerFixed:
    """
    Clean Donor-Boundary Piece-Merge (DBPM) Hybrid Tokenizer:
      1. Encodes the ENTIRE input string ONCE with donor_tok (with verified newline-prefix strip on
         SentencePiece tokenizers so zero fake leading `▁` spaces are ever injected).
      2. Merges contiguous runs of >=2 donor pieces at EXACT donor token boundaries into protected
         base tokens P (never slicing shared donor tokens or mid-identifier subwords!).
      3. Decodes donor token buffers using verified newline-prefix decode on SentencePiece so zero
         leading spaces or Python indentation spaces are ever stripped!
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
        self._is_sp_prefix = _is_sp_prefix_tokenizer(donor_tok)
        self._nl_prefix: List[int] = []
        self._nl_id: Optional[int] = None
        if self._is_sp_prefix:
            self._nl_prefix = donor_tok.encode("\n", add_special_tokens=False)
            self._nl_id = self._nl_prefix[-1] if self._nl_prefix else None
            # Verify sentinel prefix on representative code probes
            for probe in ("def foo(x):", "    return x", "\n    if x != 100:", "x + 1", " x + 1"):
                full = donor_tok.encode("\n" + probe, add_special_tokens=False)
                assert full[: len(self._nl_prefix)] == self._nl_prefix, f"SP sentinel mismatch on {probe!r}"

        # Cache donor_id -> exact surface string & single-byte fallback map for recursion-free ban decomposition
        self._donor_surface_cache: Dict[int, str] = {}
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = list(bs)
        n_ext = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n_ext)
                n_ext += 1
        self._byte_to_tid: Dict[int, int] = {}
        for b, c in zip(bs, cs):
            tid = donor_tok.convert_tokens_to_ids(chr(c))
            if isinstance(tid, int) and tid >= 0 and tid != donor_tok.unk_token_id:
                self._byte_to_tid[b] = tid

    def _surf(self, tid: int) -> str:
        s = self._donor_surface_cache.get(tid)
        if s is None:
            s = decode_piece_surface_fixed(self.donor_tok, tid)
            self._donor_surface_cache[tid] = s
        return s

    def _raw_encode_no_ban(self, text: str) -> List[int]:
        if not text:
            return []
        if self._is_sp_prefix and self._nl_prefix:
            full = self.donor_tok.encode("\n" + text, add_special_tokens=False)
            if full[: len(self._nl_prefix)] == self._nl_prefix:
                return full[len(self._nl_prefix) :]
        return self.donor_tok.encode(text, add_special_tokens=False)

    def _encode_donor_exact(self, text: str) -> List[int]:
        ids = self._raw_encode_no_ban(text)
        if not self.banned_donor_ids:
            return ids
        out: List[int] = []
        for tid in ids:
            if tid not in self.banned_donor_ids:
                out.append(tid)
            else:
                s = self._surf(tid)
                for ch in s:
                    c_ids = self._raw_encode_no_ban(ch)
                    if all(cid not in self.banned_donor_ids for cid in c_ids):
                        out.extend(c_ids)
                    else:
                        # Fallback to exact single UTF-8 byte tokens (100% shared in Byte-Level BPE, 0 recursion!)
                        b_ids = [self._byte_to_tid[b] for b in ch.encode("utf-8") if b in self._byte_to_tid]
                        out.extend(b_ids if len(b_ids) == len(ch.encode("utf-8")) else c_ids)
        return out

    def encode(self, text: str) -> List[int]:
        prefix = [self.bos_id] if self.bos_id is not None else []
        donor_ids = self._encode_donor_exact(text)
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
            # Only consider strict multi-piece merges (m >= k + 2) at exact donor boundaries!
            # (Also allow single-piece replacement if exact match, though Δ_split pieces are absent from donor)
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


def _build_htok_from_pids(donor_tok, base_tok, tm, extra_sp_dec, raw_id_to_str, pids, offset, banned_donor_ids=None):
    p_s2i, extra_dec = {}, dict(extra_sp_dec)
    for k, bid in enumerate(pids):
        st = raw_id_to_str.get(bid, decode_piece_surface_fixed(base_tok, bid))
        if st and "\ufffd" not in st:
            p_s2i[st] = offset + k
        extra_dec[offset + k] = st
    return HybridSurgicalTokenizerFixed(
        donor_tok,
        p_s2i,
        extra_dec,
        bos_id=tm.bos_new_id,
        banned_donor_ids=set(banned_donor_ids) if banned_donor_ids else None,
    )


def _build_vocab_taxonomy(tok, V: int, eos_ids: List[int], device: torch.device) -> Dict:
    eos_set = set(eos_ids)
    id_surf: Dict[int, str] = {}
    sd_ids: Dict[int, int] = {}
    md_2d_ids: Dict[str, int] = {}
    md_ids: List[int] = []
    md_str: Dict[int, str] = {}
    space_ids, nl_ids, punct_ids, alpha_ids, ws_digit_ids = [], [], [], [], []

    for tid in range(V):
        s = decode_piece_surface_fixed(tok, tid)
        id_surf[tid] = s
        if s.isascii() and s.isdigit() and len(s) == 1:
            sd_ids[int(s)] = tid
        elif s.isascii() and s.isdigit() and 2 <= len(s) <= 3:
            md_ids.append(tid)
            md_str[tid] = s
            if len(s) == 2:
                md_2d_ids[s] = tid
        elif s.isascii() and s.strip().isdigit() and len(s.strip()) >= 2 and s == s.lstrip(" "):
            md_ids.append(tid)
            md_str[tid] = s

        if tid in eos_set:
            continue
        if s.isascii() and s.isdigit() and len(s) == 1:
            continue
        if s != "" and s.strip() == "":
            if "\n" in s or "\r" in s:
                nl_ids.append(tid)
            else:
                space_ids.append(tid)
        elif s.startswith(" ") and s.strip().isdigit():
            ws_digit_ids.append(tid)
        elif any(c.isalpha() for c in s):
            alpha_ids.append(tid)
        elif s != "" and all(not c.isalnum() for c in s):
            punct_ids.append(tid)

    sd_all_list = [sd_ids[d] for d in range(10)]
    sd_all_set = set(sd_all_list)

    def classify_tid(tid: int) -> str:
        if tid in eos_set:
            return "eos"
        if tid in sd_all_set:
            return "single_digit"
        s = id_surf[tid]
        if s != "" and s.strip() == "":
            return "newline" if ("\n" in s or "\r" in s) else "space"
        if s.startswith(" ") and s.strip().isdigit():
            return "ws_prefixed_digit"
        if any(c.isalpha() for c in s):
            return "alphabetic"
        if s != "" and all(not c.isalnum() for c in s):
            return "punctuation"
        return "other"

    return {
        "eos_set": eos_set,
        "id_surf": id_surf,
        "sd_ids": sd_ids,
        "sd_all_list": sd_all_list,
        "sd_all_t": torch.tensor(sd_all_list, dtype=torch.long, device=device),
        "md_2d_ids": md_2d_ids,
        "md_ids": sorted(set(md_ids)),
        "md_set": set(md_ids),
        "md_str": md_str,
        "md_t": torch.tensor(sorted(set(md_ids)), dtype=torch.long, device=device),
        "space_t": torch.tensor(space_ids, dtype=torch.long, device=device),
        "nl_t": torch.tensor(nl_ids, dtype=torch.long, device=device),
        "punct_t": torch.tensor(punct_ids, dtype=torch.long, device=device),
        "eos_t": torch.tensor(sorted(eos_set), dtype=torch.long, device=device),
        "boundary_t": torch.tensor(sorted(set(space_ids) | set(nl_ids) | set(punct_ids) | eos_set), dtype=torch.long, device=device),
        "classify_tid": classify_tid,
    }


def _get_single_digit_map(tok, V: int) -> Dict[int, int]:
    mp = {}
    for tid in range(V):
        s = decode_piece_surface_fixed(tok, tid)
        if s.isascii() and s.isdigit() and len(s) == 1:
            mp[int(s)] = tid
    return mp


def _build_single_digit_map_donor(d_tok, V_d: int) -> Dict[int, int]:
    sd = {}
    for tid in range(V_d):
        try:
            s = d_tok.decode([tid])
        except Exception:
            s = ""
        if len(s) == 1 and s.isdigit() and s.isascii():
            sd[int(s)] = tid
    assert len(sd) == 10, f"Missing donor digits: {sd}"
    return sd


def _get_exact_shared_donor_ids(tm, b_tok, d_tok, Vb: int, decode_surf_fn) -> Set[int]:
    for attr in ("donor_to_base_exact", "exact_match_map", "shared_donor_to_base"):
        mp = getattr(tm, attr, None)
        if isinstance(mp, dict) and len(mp) > 0:
            return set(mp.keys())
    b_surf_set = {decode_surf_fn(b_tok, i) for i in range(min(Vb, len(b_tok)))}
    return {did for did in range(tm.donor_vocab_size) if decode_surf_fn(d_tok, did) in b_surf_set}


def is_pure_english_lexical_word(surf: str, min_letters: int = 3) -> bool:
    """True iff token surface is optional leading space + >=min_letters pure ASCII letters."""
    if not surf or not surf.isascii():
        return False
    core = surf[1:] if surf.startswith(" ") else surf
    return len(core) >= min_letters and core.isalpha()
