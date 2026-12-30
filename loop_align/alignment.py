"""Exact UTF-8 byte-offset alignment and prefix-trie posterior teacher utilities.

Aligns any base tokenization tau_B(x) and donor tokenization tau_D(x) over the
same raw string x into synchronized byte spans:
  - EXACT_1_TO_1: identical single base and donor token
  - MERGE:        >=2 base tokens merge into 1 coarser donor token
  - SPLIT:        1 base token splits into >=2 finer donor tokens
  - MANY_TO_MANY: >=2 base tokens align to >=2 donor tokens across a span

Also implements PrefixTrieTeacher for computing exact prefix-conditional
continuation probabilities Q_D(d | h_start, prefix_bytes) from the base model's
top-K probability distribution at split boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class AlignedSpan:
    """One byte-synchronized chunk between base and donor token sequences."""

    kind: str  # "EXACT" | "MERGE" | "SPLIT" | "MANY_TO_MANY"
    byte_start: int
    byte_end: int
    base_start: int  # inclusive index into base_ids
    base_end: int    # exclusive index into base_ids
    donor_start: int  # inclusive index into donor_ids
    donor_end: int    # exclusive index into donor_ids


@dataclass
class ByteAlignmentResult:
    """Full alignment record for a single sequence pair."""

    base_ids: List[int]
    donor_ids: List[int]
    spans: List[AlignedSpan]
    # Matched post-span boundary positions for Stage-1 input-feedback KL:
    # tuples of (base_pos, donor_pos) where both prefixes end at the exact same
    # byte offset AND the immediately preceding span touched at least one new token.
    feedback_pairs: List[Tuple[int, int]]
    # MERGE spans for Stage-1 output-head chain-rule calibration:
    # tuples of (base_pre_pos, donor_tok_id, base_sub_ids)
    # where base_pre_pos is the index in base_ids predicting base_sub_ids[0].
    merge_targets: List[Tuple[int, int, List[int]]]
    # SPLIT spans for Stage-2 byte-prefix posterior distillation:
    # tuples of (base_pre_pos, donor_pre_positions, donor_sub_ids, prefix_bytes_list)
    split_targets: List[Tuple[int, List[int], List[int], List[bytes]]]
    # ALL synchronized byte-boundary positions (base_pos, donor_pos) across the
    # full sequence (including before the first new/split token) for Stage-2
    # full-sequence base-teacher projection KL.
    all_sync_pairs: List[Tuple[int, int]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.all_sync_pairs is None:
            self.all_sync_pairs = list(self.feedback_pairs)


def _is_sentencepiece_tokenizer(tokenizer) -> bool:
    """Detect SentencePiece tokenizers (e.g. Mistral, Llama-2) whose space marker is U+2581."""
    if not hasattr(tokenizer, "convert_ids_to_tokens") or not hasattr(tokenizer, "encode"):
        return False
    try:
        ids = tokenizer.encode("the", add_special_tokens=False)
        if ids:
            tok = tokenizer.convert_ids_to_tokens(int(ids[0]))
            if isinstance(tok, str) and tok.startswith("\u2581"):
                return True
    except Exception:
        pass
    return False


def _gpt2_unicode_to_byte() -> Dict[str, int]:
    """Exact inverse of GPT-2 / Llama-3 / Qwen2.5 ByteLevel BPE bytes_to_unicode()."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_byte()


def _is_bytelevel_bpe_tokenizer(tokenizer) -> bool:
    """Detect GPT-2 / Llama-3 / Qwen2.5 ByteLevel BPE tokenizers (space marker 'Ġ')."""
    if not hasattr(tokenizer, "convert_ids_to_tokens") or not hasattr(tokenizer, "encode"):
        return False
    try:
        ids = tokenizer.encode(" the", add_special_tokens=False)
        if ids:
            tok = tokenizer.convert_ids_to_tokens(int(ids[0]))
            if isinstance(tok, str) and tok.startswith("\u0120"):
                return True
    except Exception:
        pass
    return False


def decode_token_surface_bytes(
    tokenizer,
    token_id: int,
    is_sp: Optional[bool] = None,
    is_bpe: Optional[bool] = None,
) -> bytes:
    """Decode one vocabulary token ID to its canonical UTF-8 byte sequence.

    Works with exact byte fidelity across GPT-2/Llama-3/Qwen2.5 ByteLevel BPE,
    SentencePiece (preserving U+2581 spaces and <0xXX> raw byte tokens), and
    synthetic test tokenizers.
    """
    if hasattr(tokenizer, "decode_piece_bytes"):
        return tokenizer.decode_piece_bytes(token_id)

    if is_sp is None:
        is_sp = _is_sentencepiece_tokenizer(tokenizer)
    if is_sp and hasattr(tokenizer, "convert_ids_to_tokens"):
        tok_str = tokenizer.convert_ids_to_tokens(int(token_id))
        if isinstance(tok_str, str):
            if len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                try:
                    return bytes([int(tok_str[3:5], 16)])
                except ValueError:
                    pass
            return tok_str.replace("\u2581", " ").encode("utf-8", errors="replace")

    if is_bpe is None:
        is_bpe = _is_bytelevel_bpe_tokenizer(tokenizer)
    if is_bpe and hasattr(tokenizer, "convert_ids_to_tokens"):
        tok_str = tokenizer.convert_ids_to_tokens(int(token_id))
        if isinstance(tok_str, str) and tok_str and all(ch in _GPT2_U2B for ch in tok_str):
            return bytes(_GPT2_U2B[ch] for ch in tok_str)

    try:
        text = tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        text = tokenizer.decode([int(token_id)])
    return text.encode("utf-8", errors="replace")


def build_token_byte_table(
    tokenizer,
    vocab_size: Optional[int] = None,
    special_ids: Optional[set] = None,
) -> Dict[int, bytes]:
    """Precompute token_id -> UTF-8 bytes mapping for fast alignment."""
    n = vocab_size if vocab_size is not None else len(tokenizer)
    sp = special_ids if special_ids is not None else set(getattr(tokenizer, "all_special_ids", []))
    is_sp = _is_sentencepiece_tokenizer(tokenizer)
    is_bpe = False if is_sp else _is_bytelevel_bpe_tokenizer(tokenizer)
    table: Dict[int, bytes] = {}
    for tid in range(n):
        if tid in sp:
            table[tid] = b""
        else:
            table[tid] = decode_token_surface_bytes(tokenizer, tid, is_sp=is_sp, is_bpe=is_bpe)
    return table


def _cumulative_byte_offsets(
    token_ids: Sequence[int],
    byte_table: Dict[int, bytes],
) -> List[Tuple[int, int]]:
    """Return [(start_byte, end_byte), ...] for each token in token_ids."""
    spans: List[Tuple[int, int]] = []
    cur = 0
    for tid in token_ids:
        b = byte_table.get(int(tid), b"")
        nxt = cur + len(b)
        spans.append((cur, nxt))
        cur = nxt
    return spans


def align_base_and_donor_tokens(
    base_ids: Sequence[int],
    donor_ids: Sequence[int],
    base_bytes: Dict[int, bytes],
    donor_bytes: Dict[int, bytes],
    new_donor_id_set: Optional[set] = None,
) -> ByteAlignmentResult:
    """Align base_ids and donor_ids at exact UTF-8 byte boundaries.

    Args:
        base_ids: Sequence of base token IDs (excluding BOS/special prefix, or
            with zero-byte special tokens at index 0).
        donor_ids: Sequence of donor token IDs encoding the exact same string.
        base_bytes: Mapping base_id -> UTF-8 bytes.
        donor_bytes: Mapping donor_id -> UTF-8 bytes.
        new_donor_id_set: Optional set of donor IDs considered "new" (V_D \\ V_B).
            When provided, feedback_pairs focuses on boundaries where a new donor
            token (or a non-EXACT span) just completed.

    Returns:
        ByteAlignmentResult containing spans, feedback_pairs, merge_targets, and
        split_targets.
    """
    b_list = [int(t) for t in base_ids]
    d_list = [int(t) for t in donor_ids]
    b_off = _cumulative_byte_offsets(b_list, base_bytes)
    d_off = _cumulative_byte_offsets(d_list, donor_bytes)

    spans: List[AlignedSpan] = []
    bi, di = 0, 0
    nb, nd = len(b_list), len(d_list)

    # Skip leading zero-byte special tokens (e.g., BOS) in lockstep if present
    while bi < nb and di < nd and b_off[bi][0] == b_off[bi][1] and d_off[di][0] == d_off[di][1]:
        spans.append(
            AlignedSpan(
                kind="EXACT",
                byte_start=b_off[bi][0],
                byte_end=b_off[bi][1],
                base_start=bi,
                base_end=bi + 1,
                donor_start=di,
                donor_end=di + 1,
            )
        )
        bi += 1
        di += 1

    while bi < nb and di < nd:
        b_start, d_start = bi, di
        byte_start = b_off[bi][0]
        b_end_byte = b_off[bi][1]
        d_end_byte = d_off[di][1]
        bi += 1
        di += 1

        # Advance whichever side lags in cumulative bytes until synchronized
        while b_end_byte != d_end_byte:
            if b_end_byte < d_end_byte:
                if bi >= nb:
                    break
                b_end_byte = b_off[bi][1]
                bi += 1
            else:
                if di >= nd:
                    break
                d_end_byte = d_off[di][1]
                di += 1

        # Drop incomplete trailing span if seq_len truncation cut mid-alignment
        if b_end_byte != d_end_byte:
            break

        n_b = bi - b_start
        n_d = di - d_start
        if n_b == 1 and n_d == 1:
            is_new = new_donor_id_set is not None and d_list[d_start] in new_donor_id_set
            kind = "MERGE" if is_new else "EXACT"
        elif n_b >= 2 and n_d == 1:
            kind = "MERGE"
        elif n_b == 1 and n_d >= 2:
            kind = "SPLIT"
        else:
            kind = "MANY_TO_MANY"

        spans.append(
            AlignedSpan(
                kind=kind,
                byte_start=byte_start,
                byte_end=max(b_end_byte, d_end_byte),
                base_start=b_start,
                base_end=bi,
                donor_start=d_start,
                donor_end=di,
            )
        )

    feedback_pairs: List[Tuple[int, int]] = []
    all_sync_pairs: List[Tuple[int, int]] = []
    merge_targets: List[Tuple[int, int, List[int]]] = []
    split_targets: List[Tuple[int, List[int], List[int], List[bytes]]] = []

    seen_new_in_seq = False
    for sp in spans:
        # Post-span synchronized positions (the token index immediately after
        # consuming the span, which predicts the next shared/aligned token).
        b_post = sp.base_end - 1
        d_post = sp.donor_end - 1
        if b_post >= 0 and d_post >= 0 and b_post < nb - 1 and d_post < nd - 1:
            all_sync_pairs.append((b_post, d_post))
        span_is_new = (
            sp.kind != "EXACT"
            or (
                new_donor_id_set is not None
                and any(d_list[idx] in new_donor_id_set for idx in range(sp.donor_start, sp.donor_end))
            )
        )
        if span_is_new:
            seen_new_in_seq = True
        # Supervise ALL synchronized downstream positions after the first new/non-exact
        # token so long-range arithmetic/reasoning retrieval (e.g. '16' used 30 tokens
        # later in '16 - 3 = 13') backpropagates directly into f_ein('16')!
        if seen_new_in_seq and b_post >= 0 and d_post >= 0 and b_post < nb - 1 and d_post < nd - 1:
            feedback_pairs.append((b_post, d_post))

        # MERGE target: needs a valid preceding base position (base_start - 1)
        # so base hidden state h_B[base_start - 1] predicts base_ids[base_start].
        if sp.kind == "MERGE" and sp.base_start >= 1:
            d_tok = d_list[sp.donor_start]
            if new_donor_id_set is None or d_tok in new_donor_id_set:
                merge_targets.append((sp.base_start - 1, d_tok, b_list[sp.base_start : sp.base_end]))

        # SPLIT target: 1 base token split into >=2 donor tokens; needs base_start >= 1
        # and donor_start >= 1 so student hidden state predicts each donor piece.
        if sp.kind == "SPLIT" and sp.base_start >= 1 and sp.donor_start >= 1:
            d_sub = d_list[sp.donor_start : sp.donor_end]
            d_pre_positions = [sp.donor_start - 1 + j for j in range(len(d_sub))]
            prefixes: List[bytes] = []
            acc = b""
            for tok in d_sub:
                prefixes.append(acc)
                acc = acc + donor_bytes.get(tok, b"")
            split_targets.append((sp.base_start - 1, d_pre_positions, d_sub, prefixes))

    return ByteAlignmentResult(
        base_ids=b_list,
        donor_ids=d_list,
        spans=spans,
        feedback_pairs=feedback_pairs,
        merge_targets=merge_targets,
        split_targets=split_targets,
        all_sync_pairs=all_sync_pairs,
    )


def build_base_to_first_donor_map(
    base_vocab_size: int,
    base_bytes: Dict[int, bytes],
    shared_donor_to_base: Dict[int, int],
    donor_encode_first_id: Callable[[bytes], Optional[int]],
    donor_vocab_size: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Precompute static 1D lookup base_id -> first donor_id for vectorized Stage-2 KL.

    Maps every shared base token (including mapped BOS/EOS) directly to its
    shared donor ID, and every split base token (e.g. Llama '516') to its first
    donor sub-token (e.g. Qwen '5'). Unmapped special tokens receive -1.
    """
    b2d = [-1] * int(base_vocab_size)
    # 1. Exact shared tokens (takes precedence, preserves special EOS/BOS mappings)
    for d_id, b_id in shared_donor_to_base.items():
        if 0 <= b_id < base_vocab_size and 0 <= d_id < donor_vocab_size:
            if b2d[b_id] == -1:
                b2d[b_id] = int(d_id)
    # 2. Non-shared base tokens -> first donor piece of their UTF-8 surface bytes
    cache: Dict[bytes, int] = {}
    for b_id in range(int(base_vocab_size)):
        if b2d[b_id] != -1:
            continue
        surf = base_bytes.get(b_id, b"")
        if not surf:
            continue
        if surf in cache:
            b2d[b_id] = cache[surf]
        else:
            d_first = donor_encode_first_id(surf)
            val = int(d_first) if (d_first is not None and 0 <= d_first < donor_vocab_size) else -1
            cache[surf] = val
            b2d[b_id] = val
    t = torch.tensor(b2d, dtype=torch.long)
    return t.to(device) if device is not None else t


class PrefixTrieTeacher:
    """Computes exact byte-prefix conditional donor posteriors Q_D(d | h_start, prefix).

    Given a base teacher's top-K next-token probabilities P_B(a | h_start) at the
    start of a SPLIT span and a partial byte prefix p (e.g. b'51' inside b'516'),
    every continuing base candidate a whose byte string strictly extends p
    contributes P_B(a) to the first donor token of the remaining suffix s(a)[len(p):].

    Used strictly during training as a soft teacher target (0% inference cost).
    """

    def __init__(
        self,
        base_bytes: Dict[int, bytes],
        donor_encode_first_id: Callable[[bytes], Optional[int]],
        donor_vocab_size: int,
    ) -> None:
        self.base_bytes = base_bytes
        self.donor_encode_first_id = donor_encode_first_id
        self.donor_vocab_size = donor_vocab_size
        self._first_cache: Dict[bytes, Optional[int]] = {}

    def _first_donor_piece(self, rem: bytes) -> Optional[int]:
        if rem in self._first_cache:
            return self._first_cache[rem]
        tid = self.donor_encode_first_id(rem)
        self._first_cache[rem] = tid
        return tid

    def prefix_posterior_sparse(
        self,
        topk_base_ids: Sequence[int],
        topk_base_probs: Sequence[float],
        prefix_bytes: bytes,
        fallback_donor_id: Optional[int] = None,
        min_mass: float = 1e-9,
    ) -> Tuple[List[int], List[float]]:
        """Compute sparse normalized posterior Q_D(. | h_start, prefix_bytes).

        Returns:
            (donor_ids, probs) summing to 1.0 over continuing donor pieces.
        """
        mass_by_donor: Dict[int, float] = {}
        plen = len(prefix_bytes)

        for b_id, prob in zip(topk_base_ids, topk_base_probs):
            if prob <= 0.0:
                continue
            surf = self.base_bytes.get(int(b_id), b"")
            if len(surf) <= plen or not surf.startswith(prefix_bytes):
                continue
            rem = surf[plen:]
            d_next = self._first_donor_piece(rem)
            if d_next is not None and 0 <= d_next < self.donor_vocab_size:
                mass_by_donor[d_next] = mass_by_donor.get(d_next, 0.0) + float(prob)

        total = sum(mass_by_donor.values())
        if total <= min_mass:
            if fallback_donor_id is not None:
                return [int(fallback_donor_id)], [1.0]
            return [], []

        d_ids = list(mass_by_donor.keys())
        probs = [mass_by_donor[d] / total for d in d_ids]
        return d_ids, probs

    def prefix_posterior_dense(
        self,
        base_logits_1d: torch.Tensor,
        prefix_bytes: bytes,
        fallback_donor_id: Optional[int] = None,
        topk: int = 256,
    ) -> torch.Tensor:
        """Compute dense float32 posterior tensor [donor_vocab_size] on base_logits' device."""
        with torch.no_grad():
            probs_all = torch.softmax(base_logits_1d.float(), dim=-1)
            k = min(int(topk), probs_all.shape[-1])
            vals, idxs = torch.topk(probs_all, k=k, dim=-1)
            d_ids, d_probs = self.prefix_posterior_sparse(
                idxs.tolist(),
                vals.tolist(),
                prefix_bytes=prefix_bytes,
                fallback_donor_id=fallback_donor_id,
            )
            out = torch.zeros(self.donor_vocab_size, dtype=torch.float32, device=base_logits_1d.device)
            if d_ids:
                out[torch.tensor(d_ids, dtype=torch.long, device=base_logits_1d.device)] = torch.tensor(
                    d_probs, dtype=torch.float32, device=base_logits_1d.device
                )
            return out
