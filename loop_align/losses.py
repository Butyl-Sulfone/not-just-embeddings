"""Numerically stable float32 functional distillation losses for LOOP-Align.

Three tightly coupled losses matching our paper's three diagnostic mechanisms:
  1. feedback_kl_and_state_loss:
       Forward next-token KL D_KL(P_B || P_D) + scale-invariant final-layer
       cosine alignment at synchronized post-span boundaries. Evaluates through
       the frozen native base W_U during Stage 1 so both distributions share
       exact support V_B and every donor token receives 100% exposure.
  2. output_head_chain_rule_loss:
       Calibrates donor output rows w_d directly in hidden-state space:
         (a) Positive exact-Z chain-rule logit target:
               z*_d(h) = log Z_B(h) + sum_j log P_B(b_j | x, b_<j)
         (b) Free first-piece upper-bound negative suppression:
               Since P_B(b_1, ..., b_m | h) <= P_B(b_1 | h), any negative donor
               token d^- whose logit exceeds log Z_B(h) + log P_B(b_1(d^-) | h)
               is penalized with ZERO extra teacher forward passes!
  3. prefix_posterior_kl_loss:
       Stage-2 byte-prefix conditional KL D_KL(Q_D(.|h_start, p) || P_D(.|h_split))
       that heals finer-donor early stopping without vocabulary expansion.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def feedback_kl_and_state_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    teacher_hidden: Optional[torch.Tensor] = None,
    student_hidden: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    topk_kl: Optional[int] = None,
    state_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Forward next-token KL + optional cosine hidden-state loss in float32.

    Args:
        teacher_logits: Frozen base model logits [M, V] at post-span boundaries.
        student_logits: Student logits [M, V] (via frozen native W_U in Stage 1).
        teacher_hidden: Optional final hidden states [M, d] from frozen base.
        student_hidden: Optional final hidden states [M, d] from student.
        temperature: Softmax temperature (default 1.0).
        topk_kl: Optional top-K truncation on teacher logits to cut VRAM on
            128k-152k vocabularies while keeping >99.9% probability mass.
        state_weight: Weight on 1 - cos(h_D, h_B).
    """
    t_lg = teacher_logits.detach().float() / temperature
    s_lg = student_logits.float() / temperature

    if topk_kl is not None and topk_kl < t_lg.shape[-1]:
        t_top_vals, top_idx = torch.topk(t_lg, k=int(topk_kl), dim=-1)
        s_top_vals = torch.gather(s_lg, dim=-1, index=top_idx)
        t_logp = F.log_softmax(t_top_vals, dim=-1)
        t_prob = t_logp.exp()
        s_logp = F.log_softmax(s_top_vals, dim=-1)
        kl_per_pos = (t_prob * (t_logp - s_logp)).sum(dim=-1) * (temperature * temperature)
    else:
        t_logp = F.log_softmax(t_lg, dim=-1)
        t_prob = t_logp.exp()
        s_logp = F.log_softmax(s_lg, dim=-1)
        kl_per_pos = (t_prob * (t_logp - s_logp)).sum(dim=-1) * (temperature * temperature)

    # Self-focusing downstream KL: blends global mean with top-12.5% highest-disagreement
    # positions so long-range arithmetic retrieval (e.g. '16 - 3 = 13' 30 tokens later)
    # is never diluted by 200+ unaffected filler words in the sequence.
    m_pos = kl_per_pos.shape[0]
    if m_pos >= 16:
        k_focus = max(4, m_pos // 8)
        top_kl = torch.topk(kl_per_pos, k=k_focus, dim=0).values.mean()
        kl = 0.5 * kl_per_pos.mean() + 0.5 * top_kl
    else:
        kl = kl_per_pos.mean()

    state_loss = torch.zeros((), dtype=torch.float32, device=kl.device)
    if teacher_hidden is not None and student_hidden is not None and state_weight > 0.0:
        cos = F.cosine_similarity(
            student_hidden.float(), teacher_hidden.detach().float(), dim=-1
        )
        state_loss = (1.0 - cos).mean()

    total = kl + state_weight * state_loss
    metrics = {
        "feedback_kl": float(kl.detach().item()),
        "state_cos_loss": float(state_loss.detach().item()),
    }
    return total, metrics


def output_head_chain_rule_loss(
    base_hidden_pre: torch.Tensor,
    base_log_z: torch.Tensor,
    pos_wu_rows: torch.Tensor,
    pos_chain_logprob: torch.Tensor,
    neg_wu_rows: Optional[torch.Tensor] = None,
    neg_first_piece_logprob: Optional[torch.Tensor] = None,
    neg_weight: float = 1.0,
    neg_margin: float = 0.25,
    huber_delta: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact-Z chain-rule logit calibration + first-piece upper-bound negative suppression.

    Args:
        base_hidden_pre: Frozen base hidden states h_t [M, d] right before each MERGE span.
        base_log_z: Exact base log-partition logsumexp(W_U_base h_t) [M].
        pos_wu_rows: Predicted donor output rows w_{d*} [M, d] from g_psi.
        pos_chain_logprob: Exact chain-rule log Q_D(d* | h_t) = sum_j log P_B(b_j | x, b_<j) [M].
        neg_wu_rows: Optional negative donor rows [M, K_neg, d] from g_psi.
        neg_first_piece_logprob: Optional upper bound log P_B(b_1(d^-) | h_t) [M, K_neg]
            read directly from the base model's single forward pass at h_t.
        neg_weight: Weight on the negative upper-bound violation penalty.
        neg_margin: Extra safety margin below the first-piece upper bound (in nats).
        huber_delta: Huber transition threshold (robust to rare extreme log-probs).
    """
    h = base_hidden_pre.detach().float()
    log_z = base_log_z.detach().float()

    # Exact target dot product anchored to shared base partition function Z_B(h_t).
    # Clamp extreme tail log-probs (e.g. p < 3e-7) so norm-bounded W_U rows spend
    # capacity on active competing tokens rather than unattainable -40 nat tails.
    pos_lp_clamped = pos_chain_logprob.detach().float().clamp(min=-15.0, max=0.0)
    pred_pos_logit = (pos_wu_rows.float() * h).sum(dim=-1)  # [M]
    target_pos_logit = log_z + pos_lp_clamped  # [M]
    pos_loss = F.huber_loss(pred_pos_logit, target_pos_logit, delta=huber_delta)
    pos_mae = (pred_pos_logit - target_pos_logit).abs().mean()

    neg_loss = torch.zeros((), dtype=torch.float32, device=h.device)
    neg_viol_rate = 0.0
    if neg_wu_rows is not None and neg_first_piece_logprob is not None and neg_weight > 0.0:
        # [M, K_neg] — use Huber penalty (matching pos_loss scale!) instead of
        # quadratic viol^2 so rare huge violations never crush positive gradients.
        pred_neg_logit = torch.einsum("mkd,md->mk", neg_wu_rows.float(), h)
        neg_lp_clamped = neg_first_piece_logprob.detach().float().clamp(min=-12.0, max=0.0)
        upper_bound = log_z.unsqueeze(-1) + neg_lp_clamped - neg_margin
        viol = F.relu(pred_neg_logit - upper_bound)
        neg_loss = F.huber_loss(viol, torch.zeros_like(viol), delta=huber_delta)
        neg_viol_rate = float((viol > 0).float().mean().item())

    total = pos_loss + neg_weight * neg_loss
    metrics = {
        "wu_pos_loss": float(pos_loss.detach().item()),
        "wu_pos_mae": float(pos_mae.detach().item()),
        "wu_neg_loss": float(neg_loss.detach().item()),
        "wu_neg_viol_rate": neg_viol_rate,
    }
    return total, metrics


def prefix_posterior_kl_loss(
    student_logits_donor: torch.Tensor,
    target_posterior_donor: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Forward KL D_KL(Q_D(.|h_start, prefix) || P_D(.|h_split)) in float32.

    Args:
        student_logits_donor: Student logits [M, V_D] at split-prefix positions.
        target_posterior_donor: Normalized soft teacher probabilities [M, V_D].
    """
    q = target_posterior_donor.detach().float().clamp_min(0.0)
    q_sum = q.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q = q / q_sum
    log_p = F.log_softmax(student_logits_donor.float(), dim=-1)
    # Cross-entropy minus teacher entropy = exact KL >= 0
    ce = -(q * log_p).sum(dim=-1)
    q_ent = -(q * q.clamp_min(1e-12).log()).sum(dim=-1)
    kl = (ce - q_ent).clamp_min(0.0).mean()
    return kl, {"prefix_kl": float(kl.detach().item())}


def full_vocab_projected_kl_loss(
    teacher_base_logits: torch.Tensor,
    student_donor_logits: torch.Tensor,
    base_to_first_donor: torch.Tensor,
    topk: int = 256,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Vectorized exact full-vocabulary KL D_KL(Q_D(.|h_B) || P_D(.|h_D)) at sync boundaries.

    Projects the frozen base teacher's top-K probability distribution onto the
    full donor vocabulary V_D via the static lookup base_to_first_donor[V_B]
    (mapping shared tokens 1-to-1 and split base tokens to their first donor
    sub-token), then computes exact full-vocab forward KL against student logits
    WITHOUT allocating a dense [M, V_D] autograd target tensor.
    """
    t_lg = teacher_base_logits.detach().float() / temperature  # [M, V_B]
    s_lg = student_donor_logits.float() / temperature          # [M, V_D]
    k = min(int(topk), t_lg.shape[-1])

    with torch.no_grad():
        top_vals, top_b = torch.topk(t_lg, k=k, dim=-1)  # [M, K]
        d_idx = base_to_first_donor[top_b]               # [M, K]
        valid = d_idx >= 0
        # Mask invalid base tokens before softmax
        masked_vals = top_vals.masked_fill(~valid, -1e9)
        q_k = F.softmax(masked_vals, dim=-1) * valid.float()
        row_has_mass = valid.any(dim=-1)
        q_k = q_k / q_k.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if not bool(row_has_mass.any().item()):
        zero = torch.zeros((), dtype=torch.float32, device=s_lg.device)
        return zero, {"proj_kl": 0.0}

    # Exact full-vocab log-softmax over ALL V_D donor tokens!
    log_p_d = F.log_softmax(s_lg, dim=-1)  # [M, V_D]
    # Because sum_d (sum_{k: d_k=d} q_k) log p_D(d) == sum_k q_k log p_D(d_k),
    # gather gives the EXACT full-vocab cross-entropy with O(M*K) memory!
    gathered_logp = torch.gather(log_p_d, dim=-1, index=d_idx.clamp_min(0))  # [M, K]
    ce_per_row = -(q_k * gathered_logp).sum(dim=-1)  # [M]

    # Exact teacher entropy H(Q_D) under no_grad so returned scalar is exact KL >= 0
    with torch.no_grad():
        q_dense = torch.zeros((s_lg.shape[0], s_lg.shape[1]), dtype=torch.float32, device=s_lg.device)
        q_dense.scatter_add_(1, d_idx.clamp_min(0), q_k)
        q_ent = -(q_dense * q_dense.clamp_min(1e-12).log()).sum(dim=-1)
        del q_dense

    kl_per_row = (ce_per_row - q_ent).clamp_min(0.0)
    kl = kl_per_row[row_has_mass].mean() * (temperature * temperature)
    return kl, {"proj_kl": float(kl.detach().item())}
