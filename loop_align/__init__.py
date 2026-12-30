"""LOOP-Align: Autoregressive Loop-Consistent Interface Transduction.

Implements decoupled functional tokenizer transplantation grounded in the
diagnostic findings of "Not Just Embeddings: How Tokenizer Transplantation
Breaks Autoregressive Generation":
  1. Exact UTF-8 byte-offset alignment & prefix-trie posterior targets.
  2. Order-sensitive amortized interface composers (f_phi for E_in, g_psi for W_U)
     that break permutation/repeat collisions, generalize zero-shot to unseen
     donor tokens, and materialize back to static matrices (0% serving cost).
  3. Exact-Z chain-rule + first-piece upper-bound negative suppression for W_U.
  4. Anti-compensation two-stage training (frozen-backbone Stage 1 + brief
     top-layer split-boundary Stage 2).
"""

from .alignment import (
    AlignedSpan,
    ByteAlignmentResult,
    PrefixTrieTeacher,
    align_base_and_donor_tokens,
    build_base_to_first_donor_map,
    build_token_byte_table,
)
from .composer import (
    InterfaceConfig,
    OrderSensitiveComposer,
    UnorderedComposer,
    build_digit_orthonormal_basis,
    compute_subspace_energy,
)
from .losses import (
    feedback_kl_and_state_loss,
    full_vocab_projected_kl_loss,
    output_head_chain_rule_loss,
    prefix_posterior_kl_loss,
)
from .trainer import LoopAlignConfig, LoopAlignTrainer

__all__ = [
    "AlignedSpan",
    "ByteAlignmentResult",
    "PrefixTrieTeacher",
    "align_base_and_donor_tokens",
    "build_base_to_first_donor_map",
    "build_token_byte_table",
    "InterfaceConfig",
    "OrderSensitiveComposer",
    "UnorderedComposer",
    "build_digit_orthonormal_basis",
    "compute_subspace_energy",
    "feedback_kl_and_state_loss",
    "full_vocab_projected_kl_loss",
    "output_head_chain_rule_loss",
    "prefix_posterior_kl_loss",
    "LoopAlignConfig",
    "LoopAlignTrainer",
]
