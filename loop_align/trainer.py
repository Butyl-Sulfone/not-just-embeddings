"""Anti-compensation two-stage trainer for LOOP-Align.

Stage 1 (Frozen-Backbone Functional Interface Alignment):
  - 100% of transformer core weights stay frozen (backbone compensation is
    mathematically impossible).
  - Trains order-sensitive composers (f_phi for E_in, g_psi for W_U) in float32
    master weights with:
      (a) Forced-exposure post-span functional feedback KL (via frozen native W_U)
          + final-layer cosine state alignment for E_in.
      (b) Exact-Z chain-rule positive logit alignment + first-piece upper-bound
          negative suppression for W_U (reusing the SAME base teacher forward!).
  - Materializes static E_in / W_U matrices at the end of Stage 1 (0% inference cost).

Stage 2 (Brief Split-Boundary Adaptation, optional for finer donor vocabularies):
  - Unfreezes ONLY the top-K transformer layers (default K=2) + embeddings.
  - Minimizes byte-prefix conditional posterior KL on SPLIT spans plus light
    shared-boundary KL anchoring so non-split reasoning stays intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .alignment import (
    ByteAlignmentResult,
    PrefixTrieTeacher,
    align_base_and_donor_tokens,
)
from .composer import (
    InterfaceConfig,
    OrderSensitiveComposer,
    UnorderedComposer,
    compute_subspace_energy,
    pack_subtoken_table,
    smooth_norm_cap,
)
from .losses import (
    feedback_kl_and_state_loss,
    full_vocab_projected_kl_loss,
    output_head_chain_rule_loss,
    prefix_posterior_kl_loss,
)


@dataclass
class LoopAlignConfig:
    """Training configuration for LOOP-Align Stage 1 & Stage 2."""

    # Composer architecture
    d_hidden: int = 512
    n_heads: int = 8
    n_layers: int = 2
    max_subtokens: int = 12
    composer_type: str = "order_sensitive"  # "order_sensitive" | "unordered" (ablation)
    tied_composer: bool = False  # Share f_ein and g_wu on natively tied models (e.g. Llama-3.2)
    use_per_row_residual: bool = False  # Zero-init per-row FP32 residual for heterogeneous large new vocabs
    residual_lr_mult: float = 3.0
    residual_weight_decay: float = 0.05
    use_anchor_ein: bool = False
    use_anchor_wu: bool = False
    wu_max_norm_mult: float = 1.15
    ein_exact_norm_match: bool = True

    # Stage 1 (Frozen Backbone Interface Alignment)
    stage1_lr: float = 1e-3
    stage1_weight_decay: float = 1e-2
    stage1_grad_clip: float = 1.0
    feedback_weight: float = 0.5
    state_weight: float = 0.25
    wu_weight: float = 1.0
    wu_neg_weight: float = 1.0
    wu_neg_k: int = 16
    wu_neg_margin: float = 0.25
    # v2 Closed-Loop Full-Vocabulary Stage 1 parameters
    max_live_wu_slots: int = 4096
    closed_loop_new_tgt_weight: float = 6.0
    closed_loop_post_new_weight: float = 2.0
    closed_loop_hard_k: int = 16
    topk_kl: Optional[int] = 256
    kl_temperature: float = 1.0

    # Stage 2 (Brief Top-K / Dual-End Loop Polishing & Split-Boundary Healing)
    stage2_lr: float = 5e-5
    stage2_unfreeze_top_k_layers: int = 2
    stage2_unfreeze_bottom_k_layers: int = 0  # >0 unlocks Layer 0..K-1 input reading for coarser swaps!
    stage2_full_backbone: bool = False  # Unlock all transformer blocks in Stage 2 (scaling / LP-FT comparison)
    stage2_unfreeze_embeddings: bool = True
    stage2_mask_shared_embeddings: bool = True  # Keep shared native rows frozen when differential emb LR is used in coarser Stage 2
    stage2_emb_lr_mult: float = 1.0  # e.g. 6.0-10.0 for LP-FT differential embedding LR on coarser swaps
    stage2_anchor_kl_weight: float = 0.25
    # v2 Pure Byte-Consistent Teacher Distillation weights
    stage2_split_kl_weight: float = 1.0
    stage2_sync_kl_weight: float = 1.0
    stage2_use_shared_sync_kl: bool = False  # True for coarser/mixed swaps so single-piece base KL never suppresses new merged tokens
    stage2_ce_weight: float = 0.0  # 0.0 = pure zero-drift teacher KL; >0 for coarser polishing
    stage2_ce_new_weight: float = 2.0  # Extra CE weight on new donor target tokens during coarser polishing
    stage2_grad_clip: float = 1.0

    # Precision
    use_bf16_backbone: bool = True


def _get_transformer_layers(model: nn.Module) -> Optional[nn.ModuleList]:
    """Locate transformer block ModuleList across Llama/Qwen/OLMo/Phi/synthetic models."""
    for path in [
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]:
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    return None


def _forward_hidden_and_logits(
    model: nn.Module,
    input_ids: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified forward returning (final_hidden_states [B, T, d], logits [B, T, V]).

    Calls model.model(...) + lm_head directly when available so intermediate
    layer hidden states are NOT retained in VRAM (saves ~4x activation memory).
    """
    backbone = getattr(model, "model", None)
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if backbone is not None and lm_head is not None:
        kwargs = {"use_cache": False}
        if input_ids is not None:
            kwargs["input_ids"] = input_ids
        if inputs_embeds is not None:
            kwargs["inputs_embeds"] = inputs_embeds
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        out = backbone(**kwargs)
        h_last = out.last_hidden_state
        logits = lm_head(h_last)
        return h_last, logits

    kwargs = {"use_cache": False, "output_hidden_states": True}
    if input_ids is not None:
        kwargs["input_ids"] = input_ids
    if inputs_embeds is not None:
        kwargs["inputs_embeds"] = inputs_embeds
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = model(**kwargs)
    return out.hidden_states[-1], out.logits


class LoopAlignTrainer:
    """Two-stage functional interface alignment trainer for any CausalLM."""

    def __init__(
        self,
        base_model: nn.Module,
        donor_vocab_size: int,
        shared_donor_to_base: Dict[int, int],
        new_donor_ids: Sequence[int],
        new_donor_subtokens: Sequence[Sequence[int]],
        cfg: LoopAlignConfig,
        device: torch.device,
        anchor_ein_vecs: Optional[torch.Tensor] = None,
        anchor_wu_vecs: Optional[torch.Tensor] = None,
        digit_basis_u: Optional[torch.Tensor] = None,
    ) -> None:
        self.model = base_model.to(device)
        self.device = device
        self.cfg = cfg
        self.donor_vocab_size = int(donor_vocab_size)
        self.shared_donor_to_base = dict(shared_donor_to_base)
        self.new_donor_ids = [int(t) for t in new_donor_ids]
        self.new_donor_set = set(self.new_donor_ids)
        self.new_id_to_slot = {tid: i for i, tid in enumerate(self.new_donor_ids)}
        self.digit_basis_u = digit_basis_u.to(device) if digit_basis_u is not None else None

        # Snapshot frozen native E_in and W_U on device (float32 copies for composers)
        E_base = self.model.get_input_embeddings().weight.detach().float().clone().to(device)
        W_base = self.model.get_output_embeddings().weight.detach().float().clone().to(device)
        self.E_base = E_base
        self.W_base = W_base
        self.d_model = E_base.shape[1]
        self.base_vocab_size = E_base.shape[0]

        # Reference median norms across shared base tokens
        sh_base_ids = sorted(set(self.shared_donor_to_base.values()))
        if sh_base_ids:
            sh_t = torch.tensor(sh_base_ids, dtype=torch.long, device=device)
            self.med_ein_norm = float(E_base[sh_t].norm(dim=-1).median().item())
            self.med_wu_norm = float(W_base[sh_t].norm(dim=-1).median().item())
        else:
            self.med_ein_norm = float(E_base.norm(dim=-1).median().item())
            self.med_wu_norm = float(W_base.norm(dim=-1).median().item())

        # Pack sub-token lookup tables for all new donor tokens
        self.sub_ids, self.sub_lens = pack_subtoken_table(
            new_donor_subtokens,
            max_subtokens=cfg.max_subtokens,
            pad_id=0,
            device=device,
        )
        # First base sub-token ID for every new donor token (used for free
        # first-piece & sibling multi-piece upper-bound negative suppression on W_U!)
        self.first_base_sub_ids = self.sub_ids[:, 0].clone()  # [N_new]
        self.new_donor_subtokens_list: List[List[int]] = [
            [int(x) for x in s[: cfg.max_subtokens]] if s else [0]
            for s in new_donor_subtokens
        ]
        # Index sibling new donor slots sharing the same first base sub-token
        # (e.g. '35' -> siblings '30', '36', '350', '351', ... for tight free bounds!)
        self.first_piece_to_slots: Dict[int, List[int]] = {}
        for slot, sub in enumerate(self.new_donor_subtokens_list):
            if sub:
                self.first_piece_to_slots.setdefault(sub[0], []).append(slot)

        self.anchor_ein = anchor_ein_vecs.detach().float().to(device) if anchor_ein_vecs is not None else None
        self.anchor_wu = anchor_wu_vecs.detach().float().to(device) if anchor_wu_vecs is not None else None

        # Precompute lookup maps for vectorized donor -> base/new embedding assembly
        # donor_is_new[d] = True iff d in new_donor_ids
        # donor_lookup_idx[d] = slot index in new_donor_ids if new, else mapped base_id
        donor_is_new = torch.zeros(self.donor_vocab_size, dtype=torch.bool, device=device)
        donor_lookup = torch.zeros(self.donor_vocab_size, dtype=torch.long, device=device)
        for d_id, b_id in self.shared_donor_to_base.items():
            if 0 <= d_id < self.donor_vocab_size:
                donor_lookup[d_id] = int(b_id)
        for slot, d_id in enumerate(self.new_donor_ids):
            if 0 <= d_id < self.donor_vocab_size:
                donor_is_new[d_id] = True
                donor_lookup[d_id] = slot
        self.donor_is_new = donor_is_new
        self.donor_lookup = donor_lookup

        # Build f_phi (E_in) and g_psi (W_U) in strict FP32 master precision
        cls = OrderSensitiveComposer if cfg.composer_type == "order_sensitive" else UnorderedComposer
        ein_cfg = InterfaceConfig(
            d_model=self.d_model,
            d_hidden=cfg.d_hidden,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            max_subtokens=cfg.max_subtokens,
            use_anchor_feature=cfg.use_anchor_ein and self.anchor_ein is not None,
            target_ref_norm=self.med_ein_norm,
            exact_norm_match=cfg.ein_exact_norm_match,
        )
        wu_cfg = InterfaceConfig(
            d_model=self.d_model,
            d_hidden=cfg.d_hidden,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            max_subtokens=cfg.max_subtokens,
            use_anchor_feature=cfg.use_anchor_wu and self.anchor_wu is not None,
            target_ref_norm=self.med_wu_norm,
            max_norm_mult=cfg.wu_max_norm_mult,
            exact_norm_match=False,
        )
        self.f_ein = cls(ein_cfg).to(device)
        if cfg.tied_composer:
            self.g_wu = self.f_ein
            comp_params = list(self.f_ein.parameters())
        else:
            self.g_wu = cls(wu_cfg).to(device)
            comp_params = list(self.f_ein.parameters()) + list(self.g_wu.parameters())

        # Optional zero-init per-row FP32 residuals (prevents heterogeneous cross-talk
        # across 18k+ new donor tokens while keeping zero-shot composer for unseen tokens!)
        self.ein_res: Optional[nn.Parameter] = None
        self.wu_res: Optional[nn.Parameter] = None
        res_params: List[nn.Parameter] = []
        if cfg.use_per_row_residual and len(self.new_donor_ids) > 0:
            self.ein_res = nn.Parameter(
                torch.zeros((len(self.new_donor_ids), self.d_model), dtype=torch.float32, device=device)
            )
            res_params.append(self.ein_res)
            if cfg.tied_composer:
                self.wu_res = self.ein_res
            else:
                self.wu_res = nn.Parameter(
                    torch.zeros((len(self.new_donor_ids), self.d_model), dtype=torch.float32, device=device)
                )
                res_params.append(self.wu_res)

        self._stage1_params = comp_params + res_params

        # Pre-assembled static shared rows for W_donor (used in v2 closed-loop Stage 1)
        self.new_donor_id_t = (
            torch.tensor(self.new_donor_ids, dtype=torch.long, device=device)
            if self.new_donor_ids
            else torch.empty(0, dtype=torch.long, device=device)
        )
        w_donor_shared = torch.zeros((self.donor_vocab_size, self.d_model), dtype=torch.float32, device=device)
        for d_id, b_id in self.shared_donor_to_base.items():
            if 0 <= d_id < self.donor_vocab_size:
                w_donor_shared[d_id] = self.W_base[b_id]
        self._w_donor_shared = w_donor_shared
        sh_d_list = sorted(d for d in self.shared_donor_to_base.keys() if 0 <= d < self.donor_vocab_size)
        sh_b_list = [self.shared_donor_to_base[d] for d in sh_d_list]
        self._shared_d_t = torch.tensor(sh_d_list, dtype=torch.long, device=device) if sh_d_list else None
        self._shared_b_t = torch.tensor(sh_b_list, dtype=torch.long, device=device) if sh_b_list else None

        # Freeze 100% of base model weights during Stage 1
        self._freeze_backbone_completely()
        opt_groups = [{"params": comp_params, "lr": cfg.stage1_lr, "weight_decay": cfg.stage1_weight_decay}]
        if res_params:
            opt_groups.append({
                "params": res_params,
                "lr": cfg.stage1_lr * float(cfg.residual_lr_mult),
                "weight_decay": float(cfg.residual_weight_decay),
            })
        self.opt_stage1 = torch.optim.AdamW(opt_groups)
        self._stage1_step_count = 0
        self._wu_cache: Optional[torch.Tensor] = None

    def _freeze_backbone_completely(self) -> None:
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _apply_residual_and_norm(
        self,
        vecs: torch.Tensor,
        slots: torch.Tensor,
        is_ein: bool,
    ) -> torch.Tensor:
        res_tbl = self.ein_res if is_ein else self.wu_res
        if res_tbl is None:
            return vecs
        ref_scale = self.med_ein_norm if is_ein else self.med_wu_norm
        out = vecs + ref_scale * res_tbl[slots]
        if is_ein:
            if self.cfg.ein_exact_norm_match:
                out = out * (self.med_ein_norm / out.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        else:
            if self.cfg.wu_max_norm_mult is not None:
                out = smooth_norm_cap(out, max_norm=self.cfg.wu_max_norm_mult * self.med_wu_norm)
        return out

    def _compose_slots(
        self,
        composer: nn.Module,
        base_table: torch.Tensor,
        anchor_table: Optional[torch.Tensor],
        slots: torch.Tensor,
        is_ein: Optional[bool] = None,
    ) -> torch.Tensor:
        """Differentiably compose rows only for the active unique new-token slots."""
        s_ids = self.sub_ids[slots]
        s_lens = self.sub_lens[slots]
        a_vecs = anchor_table[slots] if anchor_table is not None else None
        out = composer(base_table, s_ids, s_lens, a_vecs)
        if is_ein is None:
            is_ein = (composer is self.f_ein) and not self.cfg.tied_composer
        return self._apply_residual_and_norm(out, slots, is_ein=is_ein)

    def _build_donor_inputs_embeds(self, donor_ids_1d: torch.Tensor) -> torch.Tensor:
        """Assemble [1, T_D, d_model] input embeddings with live gradients through f_ein."""
        is_new = self.donor_is_new[donor_ids_1d]
        lookup = self.donor_lookup[donor_ids_1d]
        out = torch.empty((donor_ids_1d.shape[0], self.d_model), dtype=torch.float32, device=self.device)

        shared_mask = ~is_new
        if shared_mask.any():
            out[shared_mask] = self.E_base[lookup[shared_mask]]

        if is_new.any():
            active_slots, inv = torch.unique(lookup[is_new], return_inverse=True)
            composed = self._compose_slots(self.f_ein, self.E_base, self.anchor_ein, active_slots, is_ein=True)
            out[is_new] = composed[inv]

        target_dtype = self.model.get_input_embeddings().weight.dtype
        return out.to(dtype=target_dtype).unsqueeze(0)

    def stage1_step(
        self,
        aligned_batch: Sequence[ByteAlignmentResult],
        rng_generator: Optional[torch.Generator] = None,
    ) -> Dict[str, float]:
        """Run one Stage-1 frozen-backbone optimization step over a batch of aligned sequences.

        Executes ONE frozen teacher forward pass per sequence and reuses its hidden
        states and logits for BOTH:
          - Input-feedback KL + state alignment (updating f_ein), AND
          - Chain-rule exact-Z + upper-bound negative suppression (updating g_wu).
        """
        self.f_ein.train()
        self.g_wu.train()
        self.opt_stage1.zero_grad(set_to_none=True)

        valid_batch = [a for a in aligned_batch if a.feedback_pairs or a.merge_targets]
        n_fb_total = sum(1 for a in valid_batch if a.feedback_pairs and self.cfg.feedback_weight > 0.0)
        n_wu_total = sum(1 for a in valid_batch if a.merge_targets and self.cfg.wu_weight > 0.0)
        stat_acc: Dict[str, List[float]] = {
            "feedback_kl": [],
            "state_cos_loss": [],
            "wu_pos_loss": [],
            "wu_pos_mae": [],
            "wu_neg_loss": [],
            "wu_neg_viol_rate": [],
        }

        n_new = len(self.new_donor_ids)
        use_amp = self.cfg.use_bf16_backbone and self.device.type == "cuda"
        total_loss_val = 0.0
        n_fb_done = 0
        n_wu_done = 0
        did_backward = False

        # Refresh materialized W_U cache every 4 steps for exact Top-K hard-negative
        # mining across ALL n_new donor tokens (~3 ms for 18k tokens on GPU!).
        if self.cfg.wu_neg_weight > 0.0 and n_new > 1 and (
            self._wu_cache is None or self._stage1_step_count % 4 == 0
        ):
            self._wu_cache = self.g_wu.materialize(
                self.W_base, self.sub_ids, self.sub_lens, self.anchor_wu
            ).detach()
        self._stage1_step_count += 1

        for aln in valid_batch:
            b_ids = torch.tensor(aln.base_ids, dtype=torch.long, device=self.device).unsqueeze(0)
            d_ids = torch.tensor(aln.donor_ids, dtype=torch.long, device=self.device)

            # 1. Single frozen base teacher forward pass
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_base, z_base = _forward_hidden_and_logits(self.model, input_ids=b_ids)
                else:
                    h_base, z_base = _forward_hidden_and_logits(self.model, input_ids=b_ids)
                h_base = h_base.squeeze(0).float()  # [T_B, d]
                z_base = z_base.squeeze(0).float()  # [T_B, V_B]

            seq_loss = torch.zeros((), dtype=torch.float32, device=self.device)

            # 2. Input-feedback KL + final-layer state alignment for f_ein
            #    (Forced 100% exposure via donor inputs + frozen native W_U readout!)
            if aln.feedback_pairs and self.cfg.feedback_weight > 0.0:
                d_embeds = self._build_donor_inputs_embeds(d_ids)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_stud, z_stud = _forward_hidden_and_logits(self.model, inputs_embeds=d_embeds)
                else:
                    h_stud, z_stud = _forward_hidden_and_logits(self.model, inputs_embeds=d_embeds)
                h_stud = h_stud.squeeze(0)
                z_stud = z_stud.squeeze(0)

                b_pos = torch.tensor([p[0] for p in aln.feedback_pairs], dtype=torch.long, device=self.device)
                d_pos = torch.tensor([p[1] for p in aln.feedback_pairs], dtype=torch.long, device=self.device)
                l_fb, m_fb = feedback_kl_and_state_loss(
                    teacher_logits=z_base[b_pos],
                    student_logits=z_stud[d_pos],
                    teacher_hidden=h_base[b_pos],
                    student_hidden=h_stud[d_pos],
                    temperature=self.cfg.kl_temperature,
                    topk_kl=self.cfg.topk_kl,
                    state_weight=self.cfg.state_weight,
                )
                seq_loss = seq_loss + (self.cfg.feedback_weight / max(1, n_fb_total)) * l_fb
                n_fb_done += 1
                for k, v in m_fb.items():
                    stat_acc[k].append(v)

            # 3. Output-head exact-Z chain-rule + sibling/first-piece negative suppression for g_wu
            if aln.merge_targets and self.cfg.wu_weight > 0.0 and n_new > 0:
                valid_merges = [
                    (b_pre, self.new_id_to_slot[d_tok], b_sub)
                    for (b_pre, d_tok, b_sub) in aln.merge_targets
                    if d_tok in self.new_id_to_slot and b_pre + len(b_sub) <= z_base.shape[0]
                ]
                if valid_merges:
                    with torch.no_grad():
                        logp_base = F.log_softmax(z_base, dim=-1)  # [T_B, V_B]
                        logz_base = torch.logsumexp(z_base, dim=-1)  # [T_B]

                        pre_idxs: List[int] = []
                        pos_slots: List[int] = []
                        chain_lps: List[torch.Tensor] = []
                        for b_pre, slot, b_sub in valid_merges:
                            lp = torch.zeros((), dtype=torch.float32, device=self.device)
                            for offset, b_tok in enumerate(b_sub):
                                lp = lp + logp_base[b_pre + offset, int(b_tok)]
                            pre_idxs.append(b_pre)
                            pos_slots.append(slot)
                            chain_lps.append(lp)

                        pre_idx_t = torch.tensor(pre_idxs, dtype=torch.long, device=self.device)
                        pos_slot_t = torch.tensor(pos_slots, dtype=torch.long, device=self.device)
                        chain_lp_t = torch.stack(chain_lps, dim=0)
                        h_pre = h_base[pre_idx_t]
                        logz_pre = logz_base[pre_idx_t]

                        k_neg = min(int(self.cfg.wu_neg_k), max(1, n_new - 1))
                        if n_new > 1 and k_neg > 0:
                            base_ids_list = aln.base_ids
                            t_base_len = z_base.shape[0]
                            neg_slot_rows: List[List[int]] = []
                            neg_ub_rows: List[List[float]] = []
                            # Exact Top-K hard-negative mining from cached W_new across ALL n_new tokens!
                            # Finds the EXACT donor tokens currently stealing argmax at each merge point.
                            k_hard = k_neg // 2
                            hard_top_all: Optional[List[List[int]]] = None
                            if self._wu_cache is not None and k_hard > 0:
                                sc_m = h_pre @ self._wu_cache.T  # [M, n_new]
                                hard_top_all = torch.topk(
                                    sc_m, k=min(k_hard + 2, n_new), dim=-1
                                ).indices.tolist()

                            k_sib = k_neg - k_hard
                            for m_i, (b_pre, pos_sl, b_sub) in enumerate(valid_merges):
                                chosen_slots: List[int] = []
                                chosen_ubs: List[float] = []
                                seen_s = {pos_sl}

                                def _exact_div_ub(sl_idx: int) -> float:
                                    neg_sub = self.new_donor_subtokens_list[sl_idx]
                                    ub_v = 0.0
                                    for j_off, nb_tok in enumerate(neg_sub):
                                        pos_j = b_pre + j_off
                                        if pos_j >= t_base_len:
                                            break
                                        ub_v += float(logp_base[pos_j, nb_tok].item())
                                        if pos_j + 1 >= len(base_ids_list) or nb_tok != base_ids_list[pos_j + 1]:
                                            break
                                    return ub_v

                                # (1) Exact hardest argmax-stealing competitors across ALL n_new!
                                if hard_top_all is not None:
                                    for sl in hard_top_all[m_i]:
                                        if len(chosen_slots) >= k_hard:
                                            break
                                        if sl in seen_s:
                                            continue
                                        neg_sub = self.new_donor_subtokens_list[sl]
                                        if len(neg_sub) < len(b_sub) and neg_sub == list(b_sub[: len(neg_sub)]):
                                            continue
                                        seen_s.add(sl)
                                        chosen_slots.append(sl)
                                        chosen_ubs.append(_exact_div_ub(sl))

                                # (2) Same-first-piece sibling negatives
                                b1 = int(b_sub[0])
                                sibs = [s for s in self.first_piece_to_slots.get(b1, ()) if s not in seen_s]
                                if sibs and len(chosen_slots) < k_neg:
                                    n_s = min(k_sib, len(sibs), k_neg - len(chosen_slots))
                                    sib_idx = torch.randint(0, len(sibs), (n_s,), generator=rng_generator).tolist()
                                    for si in sib_idx:
                                        sl = sibs[si]
                                        if sl in seen_s:
                                            continue
                                        neg_sub = self.new_donor_subtokens_list[sl]
                                        if len(neg_sub) < len(b_sub) and neg_sub == list(b_sub[: len(neg_sub)]):
                                            continue
                                        seen_s.add(sl)
                                        chosen_slots.append(sl)
                                        chosen_ubs.append(_exact_div_ub(sl))

                                # (3) Fill remaining with random negatives
                                n_rem = k_neg - len(chosen_slots)
                                if n_rem > 0:
                                    rand_sl = torch.randint(0, n_new, (n_rem,), generator=rng_generator).tolist()
                                    for r_sl in rand_sl:
                                        if r_sl == pos_sl:
                                            r_sl = (r_sl + 1) % n_new
                                        chosen_slots.append(r_sl)
                                        chosen_ubs.append(_exact_div_ub(r_sl))

                                neg_slot_rows.append(chosen_slots)
                                neg_ub_rows.append(chosen_ubs)

                            neg_slots = torch.tensor(neg_slot_rows, dtype=torch.long, device=self.device)
                            neg_first_lp = torch.tensor(neg_ub_rows, dtype=torch.float32, device=self.device)
                        else:
                            neg_slots = None
                            neg_first_lp = None

                    if neg_slots is not None:
                        all_slots = torch.cat([pos_slot_t, neg_slots.reshape(-1)], dim=0)
                    else:
                        all_slots = pos_slot_t
                    uniq_slots, inv = torch.unique(all_slots, return_inverse=True)
                    composed_wu = self._compose_slots(self.g_wu, self.W_base, self.anchor_wu, uniq_slots)
                    m_cnt = pos_slot_t.shape[0]
                    pos_wu = composed_wu[inv[:m_cnt]]
                    neg_wu = (
                        composed_wu[inv[m_cnt:]].view(m_cnt, -1, self.d_model)
                        if neg_slots is not None
                        else None
                    )

                    l_wu, m_wu = output_head_chain_rule_loss(
                        base_hidden_pre=h_pre,
                        base_log_z=logz_pre,
                        pos_wu_rows=pos_wu,
                        pos_chain_logprob=chain_lp_t,
                        neg_wu_rows=neg_wu,
                        neg_first_piece_logprob=neg_first_lp,
                        neg_weight=self.cfg.wu_neg_weight,
                        neg_margin=self.cfg.wu_neg_margin,
                    )

                    # 3b. False-extension & non-merge negative suppression (ZERO extra teacher passes!):
                    #     At EXACT single-piece positions (e.g. base emits '4' followed by ' ',
                    #     NOT '44') AND random background contexts, enforce exact multi-piece
                    #     divergence upper bounds so '44' NEVER hijacks single-digit '4'!
                    if self.cfg.wu_neg_weight > 0.0 and n_new > 1:
                        merge_pre_set = {b_pre for (b_pre, _, _) in valid_merges}
                        base_ids_list = aln.base_ids
                        t_base_len = z_base.shape[0]
                        bg_pre_idxs: List[int] = []
                        bg_neg_slots: List[List[int]] = []
                        bg_neg_ubs: List[List[float]] = []

                        # Collect exact-span positions whose base token is a prefix of new donor tokens
                        ext_cands = [
                            t for t in range(0, min(t_base_len - 1, len(base_ids_list) - 1))
                            if t not in merge_pre_set and base_ids_list[t + 1] in self.first_piece_to_slots
                        ]
                        # Plus random non-merge background positions across the sequence
                        bg_cands = [
                            t for t in range(0, t_base_len - 1)
                            if t not in merge_pre_set
                        ]
                        k_bg_neg = min(8, n_new)
                        all_bg_pos: List[int] = []
                        max_ext = min(32, len(ext_cands))
                        if max_ext > 0:
                            pick = torch.randperm(len(ext_cands), generator=rng_generator)[:max_ext].tolist()
                            all_bg_pos.extend(ext_cands[pi] for pi in pick)
                        max_bg = min(24, len(bg_cands))
                        if max_bg > 0:
                            pick = torch.randperm(len(bg_cands), generator=rng_generator)[:max_bg].tolist()
                            all_bg_pos.extend(bg_cands[pi] for pi in pick)
                        # Deduplicate while preserving order
                        all_bg_pos = list(dict.fromkeys(all_bg_pos))
                        if all_bg_pos:
                            # Mine exact Top-K highest-logit false donor tokens across ALL n_new tokens
                            # at BOTH single-piece prefix positions ('4 ') and background contexts!
                            bg_hard: Optional[List[List[int]]] = None
                            if self._wu_cache is not None:
                                h_bg_cand = h_base[torch.tensor(all_bg_pos, dtype=torch.long, device=self.device)]
                                bg_hard = torch.topk(
                                    h_bg_cand @ self._wu_cache.T, k=k_bg_neg, dim=-1
                                ).indices.tolist()
                            for bi_idx, b_pre in enumerate(all_bg_pos):
                                if bg_hard is not None:
                                    cand_sl = bg_hard[bi_idx]
                                else:
                                    cand_sl = torch.randint(0, n_new, (k_bg_neg,), generator=rng_generator).tolist()
                                row_ub = []
                                for r_sl in cand_sl:
                                    neg_sub = self.new_donor_subtokens_list[r_sl]
                                    ub_v = 0.0
                                    for j_off, nb_tok in enumerate(neg_sub):
                                        pos_j = b_pre + j_off
                                        if pos_j >= t_base_len:
                                            break
                                        ub_v += float(logp_base[pos_j, nb_tok].item())
                                        if pos_j + 1 >= len(base_ids_list) or nb_tok != base_ids_list[pos_j + 1]:
                                            break
                                    row_ub.append(ub_v)
                                bg_pre_idxs.append(b_pre)
                                bg_neg_slots.append(cand_sl)
                                bg_neg_ubs.append(row_ub)

                        if bg_pre_idxs:
                            bg_pre_t = torch.tensor(bg_pre_idxs, dtype=torch.long, device=self.device)
                            bg_sl_t = torch.tensor(bg_neg_slots, dtype=torch.long, device=self.device)
                            bg_ub_t = torch.tensor(bg_neg_ubs, dtype=torch.float32, device=self.device).clamp(min=-12.0, max=0.0)
                            u_bg, inv_bg = torch.unique(bg_sl_t.reshape(-1), return_inverse=True)
                            comp_bg = self._compose_slots(self.g_wu, self.W_base, self.anchor_wu, u_bg)
                            bg_wu = comp_bg[inv_bg].view(len(bg_pre_idxs), k_bg_neg, self.d_model)
                            h_bg = h_base[bg_pre_t].detach().float()
                            lz_bg = logz_base[bg_pre_t].detach().float()
                            pred_bg = torch.einsum("mkd,md->mk", bg_wu.float(), h_bg)
                            ub_bg = lz_bg.unsqueeze(-1) + bg_ub_t - self.cfg.wu_neg_margin
                            viol_bg = F.relu(pred_bg - ub_bg)
                            l_bg_neg = F.huber_loss(viol_bg, torch.zeros_like(viol_bg), delta=2.0)
                            l_wu = l_wu + self.cfg.wu_neg_weight * l_bg_neg
                            m_wu["wu_neg_viol_rate"] = 0.5 * (
                                m_wu["wu_neg_viol_rate"] + float((viol_bg > 0).float().mean().item())
                            )

                    seq_loss = seq_loss + (self.cfg.wu_weight / max(1, n_wu_total)) * l_wu
                    n_wu_done += 1
                    for k, v in m_wu.items():
                        stat_acc[k].append(v)

            if seq_loss.requires_grad:
                seq_loss.backward()
                total_loss_val += float(seq_loss.detach().item())
                did_backward = True

        if did_backward:
            torch.nn.utils.clip_grad_norm_(
                list(self.f_ein.parameters()) + list(self.g_wu.parameters()),
                self.cfg.stage1_grad_clip,
            )
            self.opt_stage1.step()

        out_metrics = {
            "total_loss": total_loss_val,
            "n_fb_seqs": float(n_fb_done),
            "n_wu_seqs": float(n_wu_done),
        }
        for k, vals in stat_acc.items():
            if vals:
                out_metrics[k] = float(sum(vals) / len(vals))
        return out_metrics

    @torch.no_grad()
    def audit_geometry(self, target_slots: Optional[Sequence[int]] = None) -> Dict[str, float]:
        """Compute live Stage-1 geometry diagnostics (E_dig, W_U norm ratio)."""
        if not self.new_donor_ids:
            return {}
        if target_slots is None:
            slots = torch.arange(len(self.new_donor_ids), dtype=torch.long, device=self.device)
        else:
            slots = torch.tensor(list(target_slots), dtype=torch.long, device=self.device)

        ein_mat = self.f_ein.materialize(
            self.E_base, self.sub_ids[slots], self.sub_lens[slots],
            self.anchor_ein[slots] if self.anchor_ein is not None else None,
        )
        ein_mat = self._apply_residual_and_norm(ein_mat, slots, is_ein=True)
        if self.cfg.tied_composer:
            wu_mat = ein_mat
        else:
            wu_mat = self.g_wu.materialize(
                self.W_base, self.sub_ids[slots], self.sub_lens[slots],
                self.anchor_wu[slots] if self.anchor_wu is not None else None,
            )
            wu_mat = self._apply_residual_and_norm(wu_mat, slots, is_ein=False)
        wu_ratios = wu_mat.norm(dim=-1) / max(1e-8, self.med_wu_norm)
        ein_ratios = ein_mat.norm(dim=-1) / max(1e-8, self.med_ein_norm)
        res = {
            "ein_med_norm_ratio": float(ein_ratios.median().item()),
            "wu_med_norm_ratio": float(wu_ratios.median().item()),
            "wu_max_norm_ratio": float(wu_ratios.max().item()),
        }
        if self.digit_basis_u is not None:
            res["E_dig"] = compute_subspace_energy(ein_mat, self.digit_basis_u)
        return res

    @torch.no_grad()
    def materialize_donor_tables(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize full static donor (E_in_donor, W_U_donor) [V_D, d_model] in float32."""
        E_donor = torch.zeros((self.donor_vocab_size, self.d_model), dtype=torch.float32, device=self.device)
        W_donor = torch.zeros((self.donor_vocab_size, self.d_model), dtype=torch.float32, device=self.device)

        for d_id, b_id in self.shared_donor_to_base.items():
            if 0 <= d_id < self.donor_vocab_size:
                E_donor[d_id] = self.E_base[b_id]
                W_donor[d_id] = self.W_base[b_id]

        if self.new_donor_ids:
            all_sl = torch.arange(len(self.new_donor_ids), dtype=torch.long, device=self.device)
            new_ein = self.f_ein.materialize(self.E_base, self.sub_ids, self.sub_lens, self.anchor_ein)
            new_ein = self._apply_residual_and_norm(new_ein, all_sl, is_ein=True)
            if self.cfg.tied_composer:
                new_wu = new_ein
            else:
                new_wu = self.g_wu.materialize(self.W_base, self.sub_ids, self.sub_lens, self.anchor_wu)
                new_wu = self._apply_residual_and_norm(new_wu, all_sl, is_ein=False)
            new_t = torch.tensor(self.new_donor_ids, dtype=torch.long, device=self.device)
            E_donor[new_t] = new_ein
            W_donor[new_t] = new_wu

        return E_donor, W_donor

    def install_materialized_tables(self, target_model: Optional[nn.Module] = None) -> nn.Module:
        """Resize/replace input & output embeddings on target_model with static materialized tables.

        Always unties E_in and W_U so output-head calibration and input geometry
        stay cleanly decoupled, with ZERO extra inference overhead.
        """
        mod = target_model if target_model is not None else self.model
        E_donor, W_donor = self.materialize_donor_tables()
        dtype = mod.get_input_embeddings().weight.dtype

        in_emb = nn.Embedding(self.donor_vocab_size, self.d_model, device=self.device, dtype=dtype)
        out_head = nn.Linear(self.d_model, self.donor_vocab_size, bias=False, device=self.device, dtype=dtype)
        with torch.no_grad():
            in_emb.weight.copy_(E_donor.to(dtype=dtype))
            out_head.weight.copy_(W_donor.to(dtype=dtype))

        mod.set_input_embeddings(in_emb)
        mod.set_output_embeddings(out_head)
        if hasattr(mod, "config"):
            mod.config.vocab_size = self.donor_vocab_size
            if hasattr(mod.config, "tie_word_embeddings"):
                mod.config.tie_word_embeddings = False
        return mod

    def release_stage1_memory(self) -> None:
        """Free Stage-1-only composers, residual tables, and optimizer state before Stage 2."""
        import gc
        for attr in ("opt_stage1", "ein_res", "wu_res", "_w_donor_shared", "f_ein", "g_wu", "E_base", "W_base", "_stage1_params", "anchor_ein", "anchor_wu"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def prepare_stage2_optimizer(
        self,
        student_model: nn.Module,
    ) -> torch.optim.Optimizer:
        """Unfreeze ONLY Dual-End interface layers (bottom-K + top-K) + embeddings with differential LR."""
        for p in student_model.parameters():
            p.requires_grad_(False)

        emb_params: List[nn.Parameter] = []
        layer_params: List[nn.Parameter] = []
        seen_ids = set()

        if self.cfg.stage2_unfreeze_embeddings:
            for mod_e in (student_model.get_input_embeddings(), student_model.get_output_embeddings()):
                for p in mod_e.parameters():
                    if id(p) not in seen_ids:
                        p.requires_grad_(True)
                        emb_params.append(p)
                        seen_ids.add(id(p))

        if self.cfg.stage2_full_backbone:
            for p in student_model.parameters():
                if id(p) not in seen_ids:
                    p.requires_grad_(True)
                    layer_params.append(p)
                    seen_ids.add(id(p))
        else:
            layers = _get_transformer_layers(student_model)
            if layers is not None:
                n_l = len(layers)
                active_idxs = set()
                k_top = int(self.cfg.stage2_unfreeze_top_k_layers)
                k_bot = int(self.cfg.stage2_unfreeze_bottom_k_layers)
                if k_top > 0:
                    active_idxs.update(range(max(0, n_l - k_top), n_l))
                if k_bot > 0:
                    active_idxs.update(range(0, min(n_l, k_bot)))
                for idx in sorted(active_idxs):
                    for p in layers[idx].parameters():
                        if id(p) not in seen_ids:
                            p.requires_grad_(True)
                            layer_params.append(p)
                            seen_ids.add(id(p))

        groups = []
        if layer_params:
            groups.append({"params": layer_params, "lr": self.cfg.stage2_lr, "weight_decay": 0.01})
        if emb_params:
            # Zero weight decay ONLY when masking shared native rows (coarser/mixed Stage 2)
            # so untouched shared rows stay bit-for-bit intact; keep 0.01 WD on pure finer splits!
            mask_sh = bool(
                self.cfg.stage2_mask_shared_embeddings
                and len(self.new_donor_ids) > 0
                and self.cfg.stage2_use_shared_sync_kl
            )
            groups.append({
                "params": emb_params,
                "lr": self.cfg.stage2_lr * float(self.cfg.stage2_emb_lr_mult),
                "weight_decay": 0.0 if mask_sh else 0.01,
            })
        return torch.optim.AdamW(groups, foreach=False)

    def stage2_step(
        self,
        student_model: nn.Module,
        opt_stage2: torch.optim.Optimizer,
        aligned_batch: Sequence[ByteAlignmentResult],
        prefix_teacher: PrefixTrieTeacher,
    ) -> Dict[str, float]:
        """Run one Stage-2 byte-prefix posterior distillation step for split-boundary healing.

        Uses the frozen self.model as exact base teacher and updates ONLY the
        Stage-2 trainable subset of student_model (top-K layers + embeddings).
        """
        student_model.train()
        opt_stage2.zero_grad(set_to_none=True)
        use_amp = self.cfg.use_bf16_backbone and self.device.type == "cuda"

        valid_batch = [a for a in aligned_batch if a.split_targets or a.feedback_pairs]
        n_sp_total = sum(1 for a in valid_batch if a.split_targets)
        n_anc_total = sum(1 for a in valid_batch if a.feedback_pairs and self.cfg.stage2_anchor_kl_weight > 0.0)

        # Map shared donor IDs for optional boundary KL anchoring
        shared_d_ids = sorted(self.shared_donor_to_base.keys())
        shared_b_ids = [self.shared_donor_to_base[d] for d in shared_d_ids]
        sh_d_t = torch.tensor(shared_d_ids, dtype=torch.long, device=self.device) if shared_d_ids else None
        sh_b_t = torch.tensor(shared_b_ids, dtype=torch.long, device=self.device) if shared_b_ids else None

        sp_vals: List[float] = []
        anc_vals: List[float] = []
        total_val = 0.0
        did_backward = False

        for aln in valid_batch:
            b_ids = torch.tensor(aln.base_ids, dtype=torch.long, device=self.device).unsqueeze(0)
            d_ids = torch.tensor(aln.donor_ids, dtype=torch.long, device=self.device).unsqueeze(0)

            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, z_base = _forward_hidden_and_logits(self.model, input_ids=b_ids)
                else:
                    _, z_base = _forward_hidden_and_logits(self.model, input_ids=b_ids)
                z_base = z_base.squeeze(0).float()

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, z_stud = _forward_hidden_and_logits(student_model, input_ids=d_ids)
            else:
                _, z_stud = _forward_hidden_and_logits(student_model, input_ids=d_ids)
            z_stud = z_stud.squeeze(0).float()

            seq_total = torch.zeros((), dtype=torch.float32, device=self.device)
            split_pos_set = set()

            # 1. Exact byte-prefix posterior KL on SPLIT spans (replaces noisy 1-hot CE
            #    inside split tokens with exact soft teacher posterior Q_D(.|h_start, prefix)!)
            if aln.split_targets:
                stud_rows: List[torch.Tensor] = []
                targ_rows: List[torch.Tensor] = []
                for b_pre, d_pre_list, d_sub, pref_list in aln.split_targets:
                    base_lg = z_base[b_pre]
                    for d_pre, d_gold, pref_bytes in zip(d_pre_list, d_sub, pref_list):
                        q_dense = prefix_teacher.prefix_posterior_dense(
                            base_lg,
                            prefix_bytes=pref_bytes,
                            fallback_donor_id=d_gold,
                            topk=self.cfg.topk_kl or 256,
                        )
                        stud_rows.append(z_stud[d_pre])
                        targ_rows.append(q_dense)
                        split_pos_set.add(int(d_pre))
                if stud_rows:
                    l_sp, _ = prefix_posterior_kl_loss(
                        torch.stack(stud_rows, dim=0),
                        torch.stack(targ_rows, dim=0),
                    )
                    seq_total = seq_total + l_sp / max(1, n_sp_total)
                    sp_vals.append(float(l_sp.detach().item()))

            # 2. Full-vocab calibration on all non-split positions (including exact post-number
            #    stopping boundaries & shared tokens!) so unshared tokens and digit termination
            #    stay 100% calibrated alongside split-span prefix-posterior distillation.
            t_don = d_ids.shape[1]
            if t_don >= 2:
                non_split_idx = [i for i in range(t_don - 1) if i not in split_pos_set]
                if non_split_idx:
                    ns_t = torch.tensor(non_split_idx, dtype=torch.long, device=self.device)
                    l_ns_ce = F.cross_entropy(z_stud[ns_t], d_ids[0, ns_t + 1])
                    seq_total = seq_total + (1.0 / max(1, len(valid_batch))) * l_ns_ce

            # 3. Anchor KL on synchronized post-span boundaries over shared tokens
            if (
                self.cfg.stage2_anchor_kl_weight > 0.0
                and aln.feedback_pairs
                and sh_d_t is not None
                and sh_b_t is not None
            ):
                b_pos = torch.tensor([p[0] for p in aln.feedback_pairs], dtype=torch.long, device=self.device)
                d_pos = torch.tensor([p[1] for p in aln.feedback_pairs], dtype=torch.long, device=self.device)
                l_anc, _ = feedback_kl_and_state_loss(
                    teacher_logits=z_base[b_pos][:, sh_b_t],
                    student_logits=z_stud[d_pos][:, sh_d_t],
                    state_weight=0.0,
                    topk_kl=self.cfg.topk_kl,
                )
                seq_total = seq_total + (self.cfg.stage2_anchor_kl_weight / max(1, n_anc_total)) * l_anc
                anc_vals.append(float(l_anc.detach().item()))

            if seq_total.requires_grad:
                seq_total.backward()
                total_val += float(seq_total.detach().item())
                did_backward = True

        if did_backward:
            # Preserve all shared native rows bit-for-bit intact during coarser Stage-2 polishing
            # so high embedding LR (e.g. 10x) updates ONLY the newly synthesized donor rows!
            if (
                prefix_teacher is None
                and self.cfg.stage2_mask_shared_embeddings
                and len(self.new_donor_ids) > 0
            ):
                with torch.no_grad():
                    for mod_e in (student_model.get_input_embeddings(), student_model.get_output_embeddings()):
                        for p in mod_e.parameters():
                            if p.grad is not None and p.shape[0] == self.donor_vocab_size:
                                p.grad[~self.donor_is_new] = 0.0
            params = [p for p in student_model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(params, self.cfg.stage2_grad_clip)
            opt_stage2.step()
            opt_stage2.zero_grad(set_to_none=True)

        return {
            "stage2_total_loss": total_val,
            "split_prefix_kl": float(sum(sp_vals) / len(sp_vals)) if sp_vals else 0.0,
            "anchor_kl": float(sum(anc_vals) / len(anc_vals)) if anc_vals else 0.0,
        }

    # =========================================================================
    # LOOP-Align v2 Unified Methods
    # =========================================================================
    def stage1_closed_loop_step(
        self,
        aligned_batch: Sequence[ByteAlignmentResult],
        priority_slots: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """LOOP-Align v2 Stage 1: Unified Closed-Loop Full-Vocab Donor + Teacher Feedback KL.

        Eliminates pointwise Huber regression scale mismatches by training (f_ein, g_wu)
        jointly under the EXACT full-vocabulary donor softmax denominator (V_D tokens)
        while keeping 100% of transformer backbone parameters frozen (anti-compensation).

        When n_new > max_live_wu_slots (e.g. 18,385 new tokens in Qwen2.5 -> Llama-3.1Tok),
        all n_new rows populate the exact softmax denominator via a fresh materialized
        snapshot, while exact live gradients flow through g_wu for:
          (a) every positive new target token in the sequence,
          (b) all priority_slots (e.g. 1,100 numeric tokens), AND
          (c) the exact Top-K highest-logit competing new donor tokens at every step!
        """
        self.f_ein.train()
        self.g_wu.train()
        self.opt_stage1.zero_grad(set_to_none=True)

        valid_batch = [a for a in aligned_batch if len(a.donor_ids) >= 2]
        if not valid_batch:
            return {"total_loss": 0.0, "loop_ce": 0.0, "feedback_kl": 0.0, "state_cos_loss": 0.0}

        n_new = len(self.new_donor_ids)
        n_seqs = len(valid_batch)
        use_amp = self.cfg.use_bf16_backbone and self.device.type == "cuda"
        all_new_live = (0 < n_new <= int(self.cfg.max_live_wu_slots))

        # Build fresh static full-vocab W_donor snapshot for exact full-vocab softmax
        # denominator AND exact chunked full-vocab gradient accumulation across ALL n_new rows
        # (zero top-K negative-gradient bias even when n_new = 99k in SP32k -> BPE128k!).
        base_table_wu = self.E_base if self.cfg.tied_composer else self.W_base
        anchor_wu_tbl = self.anchor_ein if self.cfg.tied_composer else self.anchor_wu
        w_donor_snap: Optional[torch.Tensor] = None
        grad_w_new_acc: Optional[torch.Tensor] = None
        if n_new > 0 and not all_new_live:
            with torch.no_grad():
                all_sl = torch.arange(n_new, dtype=torch.long, device=self.device)
                w_new_raw = self.g_wu.materialize(
                    base_table_wu, self.sub_ids, self.sub_lens, anchor_wu_tbl
                ).detach()
                w_new_snap = self._apply_residual_and_norm(w_new_raw, all_sl, is_ein=False).detach()
                w_donor_snap = self._w_donor_shared.clone()
                w_donor_snap[self.new_donor_id_t] = w_new_snap
            grad_w_new_acc = torch.zeros((n_new, self.d_model), dtype=torch.float32, device=self.device)

        loop_ce_vals: List[float] = []
        fb_kl_vals: List[float] = []
        state_vals: List[float] = []
        total_loss_val = 0.0
        did_backward = False

        backbone = getattr(self.model, "model", None)

        for aln in valid_batch:
            b_ids = torch.tensor(aln.base_ids, dtype=torch.long, device=self.device).unsqueeze(0)
            d_ids = torch.tensor(aln.donor_ids, dtype=torch.long, device=self.device)

            # 1. Single frozen base teacher forward pass (when feedback KL is active)
            h_base = None
            z_base = None
            use_fb = bool(aln.feedback_pairs) and self.cfg.feedback_weight > 0.0
            if use_fb:
                with torch.no_grad():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            h_base, z_base = _forward_hidden_and_logits(self.model, input_ids=b_ids)
                    else:
                        h_base, z_base = _forward_hidden_and_logits(self.model, input_ids=b_ids)
                    h_base = h_base.squeeze(0).float()
                    z_base = z_base.squeeze(0).float()

            # 2. Student forward through 100% FROZEN backbone with live f_ein gradients
            d_embeds = self._build_donor_inputs_embeds(d_ids)
            if backbone is not None:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_stud = backbone(inputs_embeds=d_embeds, use_cache=False).last_hidden_state.squeeze(0)
                else:
                    h_stud = backbone(inputs_embeds=d_embeds, use_cache=False).last_hidden_state.squeeze(0)
            else:
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_stud, _ = _forward_hidden_and_logits(self.model, inputs_embeds=d_embeds)
                else:
                    h_stud, _ = _forward_hidden_and_logits(self.model, inputs_embeds=d_embeds)
                h_stud = h_stud.squeeze(0)

            h_stud_f32 = h_stud.float()  # [T_D, d_model]
            seq_loss = torch.zeros((), dtype=torch.float32, device=self.device)

            # 3. Exact Full-Vocabulary Closed-Loop Donor Cross-Entropy (aligns E_in & W_U jointly!)
            inp_d = d_ids[:-1]
            tgt_d = d_ids[1:]
            h_pred = h_stud_f32[:-1]  # [T_D - 1, d_model]

            if n_new == 0:
                w_live = self._w_donor_shared
            elif all_new_live:
                all_slots = torch.arange(n_new, dtype=torch.long, device=self.device)
                live_wu = self._compose_slots(self.g_wu, base_table_wu, anchor_wu_tbl, all_slots, is_ein=False)
                w_live = self._w_donor_shared.clone()
                w_live[self.new_donor_id_t] = live_wu
            else:
                w_live = w_donor_snap  # type: ignore[assignment]

            logits_d = F.linear(h_pred, w_live)  # [T_D - 1, V_D]
            per_tok_ce = F.cross_entropy(logits_d, tgt_d, reduction="none")
            is_new_tgt = self.donor_is_new[tgt_d].float()
            is_post_new = self.donor_is_new[inp_d].float()
            tok_w = (
                1.0
                + float(self.cfg.closed_loop_new_tgt_weight) * is_new_tgt
                + float(self.cfg.closed_loop_post_new_weight) * is_post_new
            )
            w_norm = tok_w / (tok_w.sum().clamp_min(1.0) * float(n_seqs))
            l_loop_scaled = (per_tok_ce * w_norm).sum()
            seq_loss = seq_loss + l_loop_scaled
            loop_ce_vals.append(float(l_loop_scaled.detach().item()) * float(n_seqs))

            # Exact analytic dL/dW_new accumulated across ALL n_new rows (zero bias, O(chunk) VRAM!)
            if grad_w_new_acc is not None:
                with torch.no_grad():
                    probs = F.softmax(logits_d.detach(), dim=-1)
                    probs.scatter_add_(
                        1,
                        tgt_d.unsqueeze(1),
                        -torch.ones((tgt_d.shape[0], 1), dtype=probs.dtype, device=self.device),
                    )
                    grad_z = probs * w_norm.unsqueeze(1)
                    grad_w_new_acc.addmm_(grad_z[:, self.new_donor_id_t].T, h_pred.detach())
                    del probs, grad_z

            # 4. Byte-Synchronized Frozen Teacher Feedback KL + State Alignment (reusing h_stud!)
            if use_fb and h_base is not None and z_base is not None:
                b_pos = torch.tensor([p[0] for p in aln.feedback_pairs], dtype=torch.long, device=self.device)
                d_pos = torch.tensor([p[1] for p in aln.feedback_pairs], dtype=torch.long, device=self.device)
                z_stud_native = F.linear(h_stud_f32[d_pos], self.W_base)
                l_fb, m_fb = feedback_kl_and_state_loss(
                    teacher_logits=z_base[b_pos],
                    student_logits=z_stud_native,
                    teacher_hidden=h_base[b_pos],
                    student_hidden=h_stud_f32[d_pos],
                    temperature=self.cfg.kl_temperature,
                    topk_kl=self.cfg.topk_kl,
                    state_weight=self.cfg.state_weight,
                )
                seq_loss = seq_loss + (self.cfg.feedback_weight / float(n_seqs)) * l_fb
                fb_kl_vals.append(m_fb["feedback_kl"])
                state_vals.append(m_fb["state_cos_loss"])

            if seq_loss.requires_grad:
                seq_loss.backward()
                total_loss_val += float(seq_loss.detach().item())
                did_backward = True

        # Exact chunked backward pass into g_wu & wu_res over ALL n_new donor rows
        if did_backward and grad_w_new_acc is not None:
            chunk_sz = max(1024, int(self.cfg.max_live_wu_slots))
            for s in range(0, n_new, chunk_sz):
                e = min(s + chunk_sz, n_new)
                sl = torch.arange(s, e, dtype=torch.long, device=self.device)
                w_chunk = self._compose_slots(self.g_wu, base_table_wu, anchor_wu_tbl, sl, is_ein=False)
                w_chunk.backward(grad_w_new_acc[s:e])
            del grad_w_new_acc

        if did_backward:
            torch.nn.utils.clip_grad_norm_(self._stage1_params, self.cfg.stage1_grad_clip)
            self.opt_stage1.step()

        return {
            "total_loss": total_loss_val,
            "loop_ce": float(sum(loop_ce_vals) / len(loop_ce_vals)) if loop_ce_vals else 0.0,
            "feedback_kl": float(sum(fb_kl_vals) / len(fb_kl_vals)) if fb_kl_vals else 0.0,
            "state_cos_loss": float(sum(state_vals) / len(state_vals)) if state_vals else 0.0,
        }

    def stage2_pure_distill_step(
        self,
        student_model: nn.Module,
        opt_stage2: torch.optim.Optimizer,
        aligned_batch: Sequence[ByteAlignmentResult],
        prefix_teacher: Optional[PrefixTrieTeacher],
        base_to_first_donor: torch.Tensor,
    ) -> Dict[str, float]:
        """LOOP-Align v2 Stage 2: Byte-Consistent Pure Teacher Distillation & Loop Polishing.

        Works uniformly for BOTH:
          - Finer-donor split healing (stage2_ce_weight=0.0 -> zero corpus-style drift,
            even on 0%-math unlabeled prose!), AND
          - Post-Stage-1 coarser full-swap polishing (stage2_ce_weight=0.5 -> unlocks
            frequent multi-digit refinement while anchoring backbone to frozen teacher!).

        Loss over every sequence:
          1. SPLIT positions -> Exact PrefixTrieTeacher byte-prefix posterior KL.
          2. Synchronized non-split positions -> Vectorized full-vocabulary teacher
             projection KL via base_to_first_donor[V_B] (0.1 ms, zero dense target alloc!).
          3. Optional donor NLL (stage2_ce_weight) for post-Stage-1 coarser polishing.
        """
        student_model.train()
        opt_stage2.zero_grad(set_to_none=True)
        use_amp = self.cfg.use_bf16_backbone and self.device.type == "cuda"
        b2d = base_to_first_donor.to(self.device)

        valid_batch = [a for a in aligned_batch if len(a.donor_ids) >= 2]
        if not valid_batch:
            return {"stage2_total_loss": 0.0, "split_prefix_kl": 0.0, "sync_proj_kl": 0.0, "donor_ce": 0.0}

        n_seqs = len(valid_batch)
        sp_vals: List[float] = []
        sync_vals: List[float] = []
        ce_vals: List[float] = []
        total_val = 0.0
        did_backward = False

        # Right-padded micro-batched forward+backward (bit-exact parity, OOM-proof at batch=8 seq=512 & full32!)
        max_td_all = max(len(a.donor_ids) for a in valid_batch)
        if self.cfg.stage2_full_backbone:
            micro_bs = min(2, n_seqs)
        elif n_seqs > 4 or max_td_all > 400:
            micro_bs = min(4, n_seqs)
        else:
            micro_bs = n_seqs

        for chunk_start in range(0, n_seqs, micro_bs):
            chunk = valid_batch[chunk_start : chunk_start + micro_bs]
            c_n = len(chunk)
            max_tb = max(len(a.base_ids) for a in chunk)
            max_td = max(len(a.donor_ids) for a in chunk)
            b_pad = torch.zeros((c_n, max_tb), dtype=torch.long, device=self.device)
            b_mask = torch.zeros((c_n, max_tb), dtype=torch.long, device=self.device)
            d_pad = torch.zeros((c_n, max_td), dtype=torch.long, device=self.device)
            d_mask = torch.zeros((c_n, max_td), dtype=torch.long, device=self.device)
            for bi, aln in enumerate(chunk):
                lb, ld = len(aln.base_ids), len(aln.donor_ids)
                b_pad[bi, :lb] = torch.tensor(aln.base_ids, dtype=torch.long, device=self.device)
                b_mask[bi, :lb] = 1
                d_pad[bi, :ld] = torch.tensor(aln.donor_ids, dtype=torch.long, device=self.device)
                d_mask[bi, :ld] = 1

            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, z_base_all = _forward_hidden_and_logits(self.model, input_ids=b_pad, attention_mask=b_mask)
                else:
                    _, z_base_all = _forward_hidden_and_logits(self.model, input_ids=b_pad, attention_mask=b_mask)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, z_stud_all = _forward_hidden_and_logits(student_model, input_ids=d_pad, attention_mask=d_mask)
            else:
                _, z_stud_all = _forward_hidden_and_logits(student_model, input_ids=d_pad, attention_mask=d_mask)

            chunk_total = torch.zeros((), dtype=torch.float32, device=self.device)
            chunk_has_grad = False
            for bi, aln in enumerate(chunk):
                lb, ld = len(aln.base_ids), len(aln.donor_ids)
                d_ids = d_pad[bi : bi + 1, :ld]
                z_base = z_base_all[bi, :lb].float()
                z_stud = z_stud_all[bi, :ld].float()

                seq_total = torch.zeros((), dtype=torch.float32, device=self.device)
                split_pos_set = set()

                # 1. Exact byte-prefix posterior KL on SPLIT spans
                if prefix_teacher is not None and aln.split_targets and self.cfg.stage2_split_kl_weight > 0.0:
                    stud_rows: List[torch.Tensor] = []
                    targ_rows: List[torch.Tensor] = []
                    for b_pre, d_pre_list, d_sub, pref_list in aln.split_targets:
                        base_lg = z_base[b_pre]
                        for d_pre, d_gold, pref_bytes in zip(d_pre_list, d_sub, pref_list):
                            q_dense = prefix_teacher.prefix_posterior_dense(
                                base_lg,
                                prefix_bytes=pref_bytes,
                                fallback_donor_id=d_gold,
                                topk=self.cfg.topk_kl or 256,
                            )
                            stud_rows.append(z_stud[d_pre])
                            targ_rows.append(q_dense)
                            split_pos_set.add(int(d_pre))
                    if stud_rows:
                        l_sp, _ = prefix_posterior_kl_loss(
                            torch.stack(stud_rows, dim=0),
                            torch.stack(targ_rows, dim=0),
                        )
                        seq_total = seq_total + (self.cfg.stage2_split_kl_weight / float(n_seqs)) * l_sp
                        sp_vals.append(float(l_sp.detach().item()))

                # 2. Synchronized boundary teacher KL on non-split positions:
                #    - Pure split mode (use_shared_sync=False): exact vectorized full-vocab projection KL
                #      via base_to_first_donor[V_B] over ALL non-split sync boundaries.
                #    - Coarser or Joint Mixed mode (use_shared_sync=True): shared-vocabulary subspace KL
                #      excluding MERGE / new-target starts so base single-piece probabilities never suppress new tokens.
                use_shared_sync = bool(self.cfg.stage2_use_shared_sync_kl or prefix_teacher is None)
                if use_shared_sync:
                    merge_pre_set = {
                        int(sp.donor_start - 1)
                        for sp in aln.spans
                        if sp.kind in ("MERGE", "MANY_TO_MANY") and sp.donor_start >= 1
                    }
                    sync_pairs = [
                        (bp, dp)
                        for (bp, dp) in aln.all_sync_pairs
                        if dp not in split_pos_set
                        and dp not in merge_pre_set
                        and (dp + 1 < d_ids.shape[1])
                        and int(d_ids[0, dp + 1].item()) not in self.new_donor_set
                        and bp < z_base.shape[0]
                        and dp < z_stud.shape[0]
                    ]
                else:
                    sync_pairs = [
                        (bp, dp)
                        for (bp, dp) in aln.all_sync_pairs
                        if dp not in split_pos_set
                        and bp < z_base.shape[0]
                        and dp < z_stud.shape[0]
                    ]
                if sync_pairs and self.cfg.stage2_sync_kl_weight > 0.0:
                    bp_t = torch.tensor([p[0] for p in sync_pairs], dtype=torch.long, device=self.device)
                    dp_t = torch.tensor([p[1] for p in sync_pairs], dtype=torch.long, device=self.device)
                    if use_shared_sync and self._shared_d_t is not None and self._shared_b_t is not None:
                        l_sync, m_sync = feedback_kl_and_state_loss(
                            teacher_logits=z_base[bp_t][:, self._shared_b_t],
                            student_logits=z_stud[dp_t][:, self._shared_d_t],
                            temperature=self.cfg.kl_temperature,
                            topk_kl=self.cfg.topk_kl or 256,
                            state_weight=0.0,
                        )
                        sync_vals.append(m_sync["feedback_kl"])
                    else:
                        l_sync, m_sync = full_vocab_projected_kl_loss(
                            teacher_base_logits=z_base[bp_t],
                            student_donor_logits=z_stud[dp_t],
                            base_to_first_donor=b2d,
                            topk=self.cfg.topk_kl or 256,
                            temperature=self.cfg.kl_temperature,
                        )
                        sync_vals.append(m_sync["proj_kl"])
                    seq_total = seq_total + (self.cfg.stage2_sync_kl_weight / float(n_seqs)) * l_sync

                # 3. Optional donor NLL (used in post-Stage-1 coarser/mixed polishing; 0.0 for pure finer distillation!)
                if self.cfg.stage2_ce_weight > 0.0:
                    tgt_d = d_ids[0, 1:]
                    per_ce = F.cross_entropy(z_stud[:-1], tgt_d, reduction="none")
                    is_new_t = self.donor_is_new[tgt_d].float()
                    w_ce = 1.0 + float(self.cfg.stage2_ce_new_weight) * is_new_t
                    if split_pos_set:
                        sp_mask = torch.zeros_like(w_ce)
                        for sp_p in split_pos_set:
                            if 0 <= sp_p < w_ce.shape[0]:
                                sp_mask[sp_p] = 1.0
                        w_ce = w_ce * (1.0 - sp_mask)
                    l_ce = (per_ce * w_ce).sum() / w_ce.sum().clamp_min(1.0)
                    seq_total = seq_total + (self.cfg.stage2_ce_weight / float(n_seqs)) * l_ce
                    ce_vals.append(float(l_ce.detach().item()))

                if seq_total.requires_grad:
                    chunk_total = chunk_total + seq_total
                    total_val += float(seq_total.detach().item())
                    chunk_has_grad = True
                    did_backward = True

            if chunk_has_grad:
                chunk_total.backward()
            del z_base_all, z_stud_all, chunk_total

        if did_backward:
            # Preserve all shared native rows bit-for-bit intact during coarser/mixed Stage-2 polishing
            # so high embedding LR (e.g. 10x) updates ONLY the newly synthesized donor rows!
            if (
                self.cfg.stage2_mask_shared_embeddings
                and len(self.new_donor_ids) > 0
                and self.cfg.stage2_use_shared_sync_kl
            ):
                with torch.no_grad():
                    for mod_e in (student_model.get_input_embeddings(), student_model.get_output_embeddings()):
                        for p in mod_e.parameters():
                            if p.grad is not None and p.shape[0] == self.donor_vocab_size:
                                p.grad[~self.donor_is_new] = 0.0
            params = [p for p in student_model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(params, self.cfg.stage2_grad_clip)
            opt_stage2.step()
            opt_stage2.zero_grad(set_to_none=True)

        return {
            "stage2_total_loss": total_val,
            "split_prefix_kl": float(sum(sp_vals) / len(sp_vals)) if sp_vals else 0.0,
            "sync_proj_kl": float(sum(sync_vals) / len(sync_vals)) if sync_vals else 0.0,
            "donor_ce": float(sum(ce_vals) / len(ce_vals)) if ce_vals else 0.0,
        }
