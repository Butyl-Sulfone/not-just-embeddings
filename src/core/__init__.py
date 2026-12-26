"""Core library for tokenizer transplantation diagnosis and subspace surgery."""
from .initializers import (
    TransplantMatrices,
    apply_transplant_to_model,
    build_focus_matrices,
    build_fvt_matrices,
    build_mean_matrices,
    build_omp_matrices,
    build_tokalign_init_matrices,
    build_transplant_matrices,
)
from .delta_surgery import (
    HybridSurgicalTokenizer,
    compute_delta_merge_map,
    compute_delta_split_map,
    compute_exposure_closure,
    fair_rank,
    score_delta_merge_micd,
    score_delta_split_all_methods,
)
