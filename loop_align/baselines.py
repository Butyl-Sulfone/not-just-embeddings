"""Faithful reference implementations of external SOTA tokenizer-transfer baselines.

Provides:
  1. FOCUS (Dobler & de Melo, EMNLP 2023): exact sparsemax convex combination of
     Top-K cosine-nearest overlapping shared base tokens.
  2. TokenSurgeon / OMP-16 (Goddard & Neto, 2025; Pati et al., 1993): greedy
     Orthogonal Matching Pursuit over shared base anchors.
  3. ULD (Boizard et al., 2024, Universal Logit Distillation): exact 1D Wasserstein
     (L1) distance between descending-sorted teacher and student probability vectors.
  4. LoRA (Hu et al., ICLR 2022): lightweight dependency-free LoRA linear wrappers
     with exact post-training weight merging.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact Martins & Astudillo (2016) sparsemax projection onto the probability simplex."""
    z = logits - logits.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k_range = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    k_range = k_range.view(*view_shape)

    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (1.0 + k_range * z_sorted) > cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (torch.gather(cumsum, dim, k_z - 1) - 1.0) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


@torch.no_grad()
def focus_initialize_rows(
    E_base: torch.Tensor,
    W_base: torch.Tensor,
    shared_base_ids: torch.Tensor,
    sub_ids: torch.Tensor,
    sub_lens: torch.Tensor,
    topk: int = 64,
    temperature: float = 0.05,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FOCUS (Dobler & de Melo, EMNLP 2023) sparsemax semantic-anchor initialization.

    For each new token, builds a query representation from its constituent base
    sub-tokens, finds the Top-K most cosine-similar overlapping shared base tokens,
    computes exact sparsemax weights, and forms convex combinations in E_in and W_U.
    """
    device = E_base.device
    E_f = E_base.float()
    W_f = W_base.float()

    sh_ids = shared_base_ids.to(device=device, dtype=torch.long)
    E_sh = E_f[sh_ids]  # [N_sh, d]
    W_sh = W_f[sh_ids]
    E_sh_norm = F.normalize(E_sh, dim=-1)  # [N_sh, d]

    n_new = sub_ids.shape[0]
    d_model = E_f.shape[1]
    out_E = torch.empty((n_new, d_model), dtype=torch.float32, device=device)
    out_W = torch.empty((n_new, d_model), dtype=torch.float32, device=device)

    pos = torch.arange(sub_ids.shape[1], device=device).unsqueeze(0)
    k_eff = min(int(topk), int(sh_ids.numel()))

    for start in range(0, n_new, chunk_size):
        end = min(n_new, start + chunk_size)
        s_id = sub_ids[start:end]
        s_len = sub_lens[start:end]
        mask = (pos < s_len.unsqueeze(1)).unsqueeze(-1).float()
        q = (F.embedding(s_id, E_f) * mask).sum(dim=1) / s_len.unsqueeze(1).float().clamp_min(1.0)
        q_norm = F.normalize(q, dim=-1)  # [C, d]

        sims = q_norm @ E_sh_norm.T  # [C, N_sh]
        top_vals, top_idx = torch.topk(sims, k=k_eff, dim=-1)
        weights = sparsemax(top_vals / max(1e-4, float(temperature)), dim=-1)  # [C, K]
        # Fallback to uniform top-1 if sparsemax degenerates numerically
        bad = weights.sum(dim=-1) <= 1e-6
        if bad.any():
            weights[bad] = 0.0
            weights[bad, 0] = 1.0

        out_E[start:end] = torch.einsum("ck,ckd->cd", weights, E_sh[top_idx])
        out_W[start:end] = torch.einsum("ck,ckd->cd", weights, W_sh[top_idx])

    return out_E, out_W


def uld_sorted_wasserstein_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    topk: int = 512,
    temperature: float = 1.0,
) -> torch.Tensor:
    """ULD (Boizard et al., 2024): 1D Wasserstein / L1 loss on descending-sorted probabilities.

    Args:
        teacher_logits: [N, V_T] float32 logits from frozen teacher.
        student_logits: [N, V_S] float32 logits from student.
        topk: Number of top sorted probability entries compared (512 covers >99.9% mass).
        temperature: Softmax temperature.
    """
    t_inv = 1.0 / max(1e-4, float(temperature))
    with torch.no_grad():
        p_t = F.softmax(teacher_logits.float() * t_inv, dim=-1)
        k_t = min(int(topk), p_t.shape[-1])
        p_t_sorted = torch.topk(p_t, k=k_t, dim=-1).values

    p_s = F.softmax(student_logits.float() * t_inv, dim=-1)
    k_s = min(int(topk), p_s.shape[-1])
    p_s_sorted = torch.topk(p_s, k=k_s, dim=-1).values

    k_max = max(k_t, k_s)
    if k_t < k_max:
        p_t_sorted = F.pad(p_t_sorted, (0, k_max - k_t))
    if k_s < k_max:
        p_s_sorted = F.pad(p_s_sorted, (0, k_max - k_s))

    return (p_t_sorted - p_s_sorted).abs().sum(dim=-1).mean()


@torch.no_grad()
def omp_initialize_rows(
    E_base: torch.Tensor,
    W_base: torch.Tensor,
    shared_base_ids: torch.Tensor,
    sub_ids: torch.Tensor,
    sub_lens: torch.Tensor,
    n_anchors: int = 16,
    shortlist_k: int = 512,
    ridge_eps: float = 1e-4,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """TokenSurgeon / OMP-16 (Goddard & Neto, 2025) greedy sparse-anchor initialization.

    For each new token, computes the constituent base piece average as query,
    greedily selects up to `n_anchors` shared base anchors via Orthogonal Matching
    Pursuit (Modified Gram-Schmidt residual projection), solves ridge-stabilized
    least squares in E_in space, and applies the identical weights in W_U space.
    """
    device = E_base.device
    E_f = E_base.float()
    W_f = W_base.float()

    sh_ids = shared_base_ids.to(device=device, dtype=torch.long)
    E_sh = E_f[sh_ids]  # [N_sh, d]
    W_sh = W_f[sh_ids]
    E_sh_norm = F.normalize(E_sh, dim=-1)

    n_new = sub_ids.shape[0]
    d_model = E_f.shape[1]
    out_E = torch.empty((n_new, d_model), dtype=torch.float32, device=device)
    out_W = torch.empty((n_new, d_model), dtype=torch.float32, device=device)

    pos = torch.arange(sub_ids.shape[1], device=device).unsqueeze(0)
    m_eff = min(int(shortlist_k), int(sh_ids.numel()))
    k_eff = min(int(n_anchors), m_eff)
    eye_k = torch.eye(k_eff, device=device, dtype=torch.float32).unsqueeze(0)

    for start in range(0, n_new, chunk_size):
        end = min(n_new, start + chunk_size)
        c_sz = end - start
        s_id = sub_ids[start:end]
        s_len = sub_lens[start:end]
        mask = (pos < s_len.unsqueeze(1)).unsqueeze(-1).float()
        q_raw = (F.embedding(s_id, E_f) * mask).sum(dim=1) / s_len.unsqueeze(1).float().clamp_min(1.0)
        q_norm = F.normalize(q_raw, dim=-1)

        sims = q_norm @ E_sh_norm.T  # [C, N_sh]
        cand_idx = torch.topk(sims, k=m_eff, dim=-1).indices  # [C, M]
        D = E_sh_norm[cand_idx]  # [C, M, d]

        res = q_norm.clone()
        used = torch.zeros((c_sz, m_eff), dtype=torch.bool, device=device)
        Q_sel = torch.zeros((c_sz, k_eff, d_model), dtype=torch.float32, device=device)
        chosen_local = torch.zeros((c_sz, k_eff), dtype=torch.long, device=device)
        ar = torch.arange(c_sz, device=device)

        for step in range(k_eff):
            corr = torch.einsum("cmd,cd->cm", D, res).abs()
            corr.masked_fill_(used, -1.0)
            best = corr.argmax(dim=-1)
            used.scatter_(1, best.unsqueeze(1), True)
            chosen_local[:, step] = best

            v = D[ar, best]  # [C, d]
            if step > 0:
                q_prev = Q_sel[:, :step, :]  # [C, step, d]
                proj = torch.einsum("ckd,cd->ck", q_prev, v)
                v = v - torch.einsum("ck,ckd->cd", proj, q_prev)
            v_norm = v.norm(dim=-1, keepdim=True)
            v_unit = torch.where(v_norm > 1e-6, v / v_norm.clamp_min(1e-8), torch.zeros_like(v))
            Q_sel[:, step, :] = v_unit
            res = res - (res * v_unit).sum(dim=-1, keepdim=True) * v_unit

        chosen_sh = torch.gather(cand_idx, dim=1, index=chosen_local)  # [C, K]
        A_E = E_sh[chosen_sh]  # [C, K, d]
        A_W = W_sh[chosen_sh]  # [C, K, d]

        gram = torch.bmm(A_E, A_E.transpose(1, 2)) + float(ridge_eps) * eye_k
        rhs = torch.einsum("ckd,cd->ck", A_E, q_raw).unsqueeze(-1)
        coeffs = torch.linalg.solve(gram, rhs).squeeze(-1)  # [C, K]

        out_E[start:end] = torch.einsum("ck,ckd->cd", coeffs, A_E)
        out_W[start:end] = torch.einsum("ck,ckd->cd", coeffs, A_W)

    return out_E, out_W


class LoRALinear(nn.Module):
    """Exact dependency-free LoRA wrapper (Hu et al., 2022) with FP32 adapter params."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        dev = self.base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta_w.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


DEFAULT_LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv_proj", "gate_up_proj",
)


def inject_lora_adapters(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 64.0,
    target_names: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> List[nn.Parameter]:
    """Replace matching nn.Linear projections with LoRALinear and return trainable LoRA params."""
    targets = set(target_names)
    lora_params: List[nn.Parameter] = []
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, rank=rank, alpha=alpha)
                setattr(module, child_name, wrapped)
                lora_params.extend([wrapped.lora_A, wrapped.lora_B])
    return lora_params


def merge_lora_adapters(model: nn.Module) -> None:
    """Fold all LoRALinear adapters back into base nn.Linear modules in-place."""
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_to_linear())
