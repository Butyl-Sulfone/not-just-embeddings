"""Order-sensitive amortized interface composers (f_phi for E_in, g_psi for W_U).

Directly addresses three failure modes established in our diagnostic paper:
  1. Permutation & repetition collisions ('123' vs '321', '11' vs '111') via
     dual forward/reverse positional encodings + non-commutative sequence
     composition over base sub-token embeddings.
  2. Rare/unseen donor token sparsity (~6 updates in 5M CPT, 0 for unseen tokens)
     via shared amortized parameters (10M-25M params, ~50x smaller than ZeTT).
  3. Output-head norm blowups (3.3-3.6x median) via differentiable smooth norm
     trust-region bounding on g_psi outputs.

After Stage-1 training, calling .materialize() produces ordinary static
E_in / W_U matrices with ZERO inference-time latency or memory overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class InterfaceConfig:
    """Hyperparameters for an amortized interface composer."""

    d_model: int
    d_hidden: int = 512
    n_heads: int = 8
    n_layers: int = 2
    max_subtokens: int = 12
    dropout: float = 0.0
    use_anchor_feature: bool = False
    # Differentiable trust-region norm bound (especially critical for W_U).
    # When max_norm_mult is set, output norms are smoothly bounded to
    # <= max_norm_mult * target_ref_norm.
    target_ref_norm: float = 1.0
    max_norm_mult: Optional[float] = None
    # Whether to match exact norm (useful for E_in) vs bounded norm (useful for W_U)
    exact_norm_match: bool = False


def build_digit_orthonormal_basis(digit_rows: torch.Tensor) -> torch.Tensor:
    """Return orthonormal basis U_digit [d_model, k] spanning the 10 digit rows."""
    # QR decomposition on [d_model, k] in float32
    q, _ = torch.linalg.qr(digit_rows.float().T, mode="reduced")
    return q.contiguous()


def compute_subspace_energy(vectors: torch.Tensor, basis_u: torch.Tensor) -> float:
    """Compute mean target-free vector energy E_U(m) = ||U^T m||^2 / ||m||^2."""
    v = vectors.float()
    u = basis_u.to(device=v.device, dtype=torch.float32)
    proj = v @ u  # [N, k]
    num = (proj * proj).sum(dim=-1)
    den = (v * v).sum(dim=-1).clamp_min(1e-12)
    return float((num / den).mean().item())


def smooth_norm_cap(x: torch.Tensor, max_norm: float, eps: float = 1e-8) -> torch.Tensor:
    """Differentiably cap vector norms smoothly at max_norm via tanh scaling.

    For ||x|| << max_norm, scaling is ~1.0 (identity); as ||x|| grows,
    the output norm smoothly saturates at max_norm without dead gradients.
    """
    norms = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    capped = max_norm * torch.tanh(norms / max_norm)
    return x * (capped / norms)


class _ComposerBlock(nn.Module):
    """Lightweight pre-norm Transformer block for short sub-token sequences."""

    def __init__(self, d_hidden: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_hidden,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_hidden)
        self.ffn = nn.Sequential(
            nn.Linear(d_hidden, d_hidden * 2),
            nn.GELU(),
            nn.Linear(d_hidden * 2, d_hidden),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(
            h, h, h,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class OrderSensitiveComposer(nn.Module):
    """Order-sensitive amortized composer mapping base sub-tokens -> donor row.

    Distinguishes anagrams ('123' != '321') and repetitions ('11' != '111') via:
      - Forward positional embedding (distance from start),
      - Reverse positional embedding (distance from end),
      - Sequence length embedding,
      - Multi-head self-attention + position-aware query pooling.
    """

    def __init__(self, cfg: InterfaceConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.d_model, cfg.d_hidden)
        self.fwd_pos_emb = nn.Embedding(cfg.max_subtokens, cfg.d_hidden)
        self.rev_pos_emb = nn.Embedding(cfg.max_subtokens, cfg.d_hidden)
        # Multiplicative FiLM positional gates break additive permutation symmetry
        # immediately at step 0 (preventing flat '123' vs '321' saddle points).
        self.fwd_pos_gate = nn.Embedding(cfg.max_subtokens, cfg.d_hidden)
        self.rev_pos_gate = nn.Embedding(cfg.max_subtokens, cfg.d_hidden)
        nn.init.normal_(self.fwd_pos_gate.weight, std=0.5)
        nn.init.normal_(self.rev_pos_gate.weight, std=0.5)
        self.len_emb = nn.Embedding(cfg.max_subtokens + 1, cfg.d_hidden)

        self.blocks = nn.ModuleList(
            [_ComposerBlock(cfg.d_hidden, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.pool_norm = nn.LayerNorm(cfg.d_hidden)
        self.pool_query = nn.Parameter(torch.randn(1, 1, cfg.d_hidden) * 0.2)
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_hidden,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )

        # Direct fast order-sensitive shortcut from raw base embeddings
        # ([first_raw, last_raw, mean_raw, rev_weighted_raw]) gives instant 1-hop
        # gradient flow (matching MLP convergence speed while breaking '123'/'321'
        # and '11'/'111' collisions immediately!).
        self.fast_order_proj = nn.Linear(cfg.d_model * 3, cfg.d_hidden)
        # Readout concatenates [first_tok, last_tok, attn_pool, fast_order] (+ optional anchor)
        out_in_dim = cfg.d_hidden * (5 if cfg.use_anchor_feature else 4)
        if cfg.use_anchor_feature:
            self.anchor_proj = nn.Linear(cfg.d_model, cfg.d_hidden)
        else:
            self.anchor_proj = None

        self.out_proj = nn.Sequential(
            nn.LayerNorm(out_in_dim),
            nn.Linear(out_in_dim, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, cfg.d_model),
        )
        # Zero-init final projection so step 0 starts cleanly at the skip baseline
        # (mean of sub-tokens or anchor vector), avoiding chaotic initial logits.
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)
        self.res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.skip_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        base_table: torch.Tensor,
        sub_ids: torch.Tensor,
        sub_lens: torch.Tensor,
        anchor_vecs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute composed rows [N, d_model] in float32.

        Args:
            base_table: Frozen base embedding or output matrix [V_B, d_model].
            sub_ids: Padded base sub-token IDs [N, L].
            sub_lens: True sub-token counts [N] in [1, L].
            anchor_vecs: Optional static anchor vectors [N, d_model].
        """
        n_tok, seq_len = sub_ids.shape
        device = sub_ids.device

        # Look up frozen base vectors in float32 (no grad into base_table)
        sub_vecs = F.embedding(sub_ids, base_table.detach().float())  # [N, L, d_model]
        ref_norm = max(1e-6, float(self.cfg.target_ref_norm))
        sub_normed = sub_vecs / ref_norm
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(n_tok, seq_len)
        valid_mask = pos < sub_lens.unsqueeze(1)  # [N, L] True for real sub-tokens
        pad_mask = ~valid_mask  # True for padding (PyTorch MHA convention)

        # Dual forward + reverse FiLM positional modulation distinguishes order & length
        fwd_idx = pos.clamp(max=self.cfg.max_subtokens - 1)
        rev_idx = (sub_lens.unsqueeze(1) - 1 - pos).clamp(min=0, max=self.cfg.max_subtokens - 1)
        len_idx = sub_lens.clamp(min=1, max=self.cfg.max_subtokens)

        pos_scale = 1.0 + 0.5 * (self.fwd_pos_gate(fwd_idx) + self.rev_pos_gate(rev_idx))
        h = (
            self.in_proj(sub_normed) * pos_scale
            + self.fwd_pos_emb(fwd_idx)
            + self.rev_pos_emb(rev_idx)
            + self.len_emb(len_idx).unsqueeze(1)
        )
        h = h * valid_mask.unsqueeze(-1).float()

        # Boolean causal mask (matches boolean key_padding_mask, zero PyTorch warnings)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask, attn_mask=causal_mask)

        h_norm = self.pool_norm(h)
        q = self.pool_query.expand(n_tok, -1, -1)
        pooled, _ = self.pool_attn(q, h_norm, h_norm, key_padding_mask=pad_mask, need_weights=False)
        pooled = pooled.squeeze(1)  # [N, d_hidden]
        first_h = h_norm[:, 0, :]
        last_idx = (sub_lens - 1).clamp(min=0, max=seq_len - 1)
        row_idx = torch.arange(n_tok, device=device)
        last_h = h_norm[row_idx, last_idx, :]

        # Direct 1-hop order-sensitive raw features: [first_raw, last_raw, mean_raw]
        w_sum = (sub_vecs * valid_mask.unsqueeze(-1).float()).sum(dim=1)
        mean_raw = w_sum / sub_lens.clamp_min(1).unsqueeze(1).float()
        first_raw = sub_normed[:, 0, :]
        last_raw = sub_normed[row_idx, last_idx, :]
        mean_normed = mean_raw / ref_norm
        fast_order = F.gelu(self.fast_order_proj(torch.cat([first_raw, last_raw, mean_normed], dim=-1)))
        seq_feat = torch.cat([first_h, last_h, pooled, fast_order], dim=-1)  # [N, 4 * d_hidden]

        if self.cfg.use_anchor_feature:
            if anchor_vecs is None:
                raise ValueError("use_anchor_feature=True requires anchor_vecs.")
            a_feat = self.anchor_proj(anchor_vecs.detach().float() / ref_norm)
            feat = torch.cat([seq_feat, a_feat], dim=-1)
            skip = anchor_vecs.detach().float()
        else:
            feat = seq_feat
            skip = mean_raw

        delta = self.out_proj(feat)
        # Keep composer delta scale-equivariant with target_ref_norm across base models
        # (e.g. Mistral med_ein=0.17 vs. Qwen2.5 med_ein=1.0).
        out = self.skip_scale * skip + self.res_gate * ref_norm * delta

        if self.cfg.exact_norm_match:
            norms = out.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out = out * (self.cfg.target_ref_norm / norms)
        elif self.cfg.max_norm_mult is not None:
            out = smooth_norm_cap(out, max_norm=self.cfg.max_norm_mult * self.cfg.target_ref_norm)

        return out

    @torch.no_grad()
    def materialize(
        self,
        base_table: torch.Tensor,
        sub_ids: torch.Tensor,
        sub_lens: torch.Tensor,
        anchor_vecs: Optional[torch.Tensor] = None,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        """Materialize static matrix [N, d_model] for 0%-overhead deployment."""
        was_training = self.training
        self.eval()
        chunks = []
        n_total = sub_ids.shape[0]
        for s in range(0, n_total, chunk_size):
            e = min(s + chunk_size, n_total)
            a_chunk = anchor_vecs[s:e] if anchor_vecs is not None else None
            chunks.append(self.forward(base_table, sub_ids[s:e], sub_lens[s:e], a_chunk))
        if was_training:
            self.train()
        return torch.cat(chunks, dim=0)


class UnorderedComposer(nn.Module):
    """Order-invariant ablation baseline (same parameter budget, no pos info).

    Directly tests whether breaking permutation/repeat collisions ('123' vs '321')
    independently improves downstream accuracy beyond subspace projection alone.
    """

    def __init__(self, cfg: InterfaceConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.d_model * 2 if cfg.use_anchor_feature else cfg.d_model
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, cfg.d_model),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.skip_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        base_table: torch.Tensor,
        sub_ids: torch.Tensor,
        sub_lens: torch.Tensor,
        anchor_vecs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n_tok, seq_len = sub_ids.shape
        device = sub_ids.device
        sub_vecs = F.embedding(sub_ids, base_table.detach().float())
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(n_tok, seq_len)
        valid_mask = (pos < sub_lens.unsqueeze(1)).unsqueeze(-1).float()
        mean_vec = (sub_vecs * valid_mask).sum(dim=1) / sub_lens.clamp_min(1).unsqueeze(1).float()

        if self.cfg.use_anchor_feature:
            if anchor_vecs is None:
                raise ValueError("use_anchor_feature=True requires anchor_vecs.")
            feat = torch.cat([mean_vec, anchor_vecs.detach().float()], dim=-1)
            skip = anchor_vecs.detach().float()
        else:
            feat = mean_vec
            skip = mean_vec

        ref_norm = max(1e-6, float(self.cfg.target_ref_norm))
        out = self.skip_scale * skip + self.res_gate * ref_norm * self.mlp(feat / ref_norm)
        if self.cfg.exact_norm_match:
            norms = out.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out = out * (self.cfg.target_ref_norm / norms)
        elif self.cfg.max_norm_mult is not None:
            out = smooth_norm_cap(out, max_norm=self.cfg.max_norm_mult * self.cfg.target_ref_norm)
        return out

    @torch.no_grad()
    def materialize(
        self,
        base_table: torch.Tensor,
        sub_ids: torch.Tensor,
        sub_lens: torch.Tensor,
        anchor_vecs: Optional[torch.Tensor] = None,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        chunks = []
        for s in range(0, sub_ids.shape[0], chunk_size):
            e = min(s + chunk_size, sub_ids.shape[0])
            a_chunk = anchor_vecs[s:e] if anchor_vecs is not None else None
            chunks.append(self.forward(base_table, sub_ids[s:e], sub_lens[s:e], a_chunk))
        if was_training:
            self.train()
        return torch.cat(chunks, dim=0)


def pack_subtoken_table(
    subtoken_lists: Sequence[Sequence[int]],
    max_subtokens: int,
    pad_id: int = 0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack list of base sub-token sequences into (sub_ids [N, L], sub_lens [N])."""
    n = len(subtoken_lists)
    max_len = min(max_subtokens, max((len(s) for s in subtoken_lists), default=1))
    max_len = max(1, max_len)
    sub_ids = torch.full((n, max_len), int(pad_id), dtype=torch.long)
    sub_lens = torch.ones(n, dtype=torch.long)
    for i, seq in enumerate(subtoken_lists):
        trimmed = list(seq[:max_len]) if seq else [int(pad_id)]
        sub_ids[i, : len(trimmed)] = torch.tensor(trimmed, dtype=torch.long)
        sub_lens[i] = len(trimmed)
    if device is not None:
        sub_ids = sub_ids.to(device)
        sub_lens = sub_lens.to(device)
    return sub_ids, sub_lens
