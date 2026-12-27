# Not Just Embeddings: How Tokenizer Transplantation Breaks Autoregressive Generation

[![CI](https://github.com/Butyl-Sulfone/not-just-embeddings/actions/workflows/ci.yml/badge.svg)](https://github.com/Butyl-Sulfone/not-just-embeddings/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-informational.svg)](requirements.txt)

Official code, diagnostic probes, aggregated result ledgers, statistical tables, and publication figure generators for **"Not Just Embeddings: How Tokenizer Transplantation Breaks Autoregressive Generation"**.

## Quick Verification (CPU Only, < 5 Seconds)

Install dependencies and run the CPU-only smoke test (verifies Python syntax, AST local import resolution, live `src/core` module imports, JSON ledger integrity, deterministic math operators `ProjDigit`/`BaseC`/`NormCap`/Gram-preserving rotation/Expected Mass, and regenerates all 6 paper figures):

```bash
pip install -r requirements.txt
python3 tests/smoke_test.py
```

To regenerate Figures 1–6 directly into `figures/`:

```bash
python3 src/make_fig1_svg.py --svg-only --output-dir figures
python3 src/make_figures.py --output-dir figures
```

## Compute & Software Environment (Reproducibility Specification)

All GPU experiments were executed on a single NVIDIA RTX PRO 6000 (96 GB VRAM) GPU totaling roughly 130 GPU-hours.

| Component | Version / Specification |
|---|---|
| Python | 3.11+ |
| PyTorch | `2.8.0+cu128` (CUDA 12.8, scaled dot-product attention) |
| Hugging Face Transformers | `4.57.6` |
| Numerical & ML Libraries | `datasets >= 2.19.0, < 4.0.0`, `numpy >= 1.26.0, < 3.0.0`, `scipy >= 1.13.0, < 2.0.0`, `scikit-learn >= 1.5.0, < 2.0.0`, `matplotlib >= 3.9.0, < 4.0.0`, `accelerate >= 1.0.0`, `safetensors >= 0.4.5`, `sentencepiece >= 0.2.0`, `tiktoken >= 0.7.0` (exact bounds in `requirements.txt`) |
| Precision, Decoding & Evaluators | Model weights in `bfloat16`; gate scoring & logit bias in `float32`; deterministic greedy decoding (`do_sample=False`, lowest-ID tie-breaking) plus 3-seed nucleus sampling control (`T=0.6`, `top_p=0.9`, Table 6A); custom deterministic Python evaluators (`src/core/eval_harness.py`, `src/tydiqa_multilingual_audit.py`; no external NLTK/spaCy/ROUGE libraries) |
| Seeds & Statistics | Seeds `2027`–`2029` (3-seed rotations, CPT replications, paired bootstraps; `2027`–`2031` for 5-seed rotations; held-out `2028` for Table 13C controls), `42` (tie-breaking, synthetic probes, hierarchical bootstraps), `123` (PCA subsampling), `999` or fixed per-seed offsets from `2027`–`2029` (matched-dimension random orthonormal subspace baselines); 10,000-draw paired bootstrap 95% CIs; exact two-sided McNemar tests; Holm–Bonferroni correction (`n=37` core contrasts) |

See [docs/ARTIFACTS_AND_LICENSES.md](docs/ARTIFACTS_AND_LICENSES.md) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the complete license, model size, and intended-use ledger across all 12 open-weight checkpoints, benchmarks, and released artifacts.

## Repository Layout & Paper Mapping

| Path | Contents & Paper Reference |
|---|---|
| `data/korean_qa_60.json` | 60 Korean polite-ending diagnostic Q&A items & scoring rules (Appendix B.1, C.1, Table 5) |
| `data/turkish_qa_60.json` | 60 Turkish factual & agglutinative inflection Q&A items (Appendix B.1, C.1, Table 5) |
| `docs/ARR_CHECKLIST.md` | Item-by-item ARR January Responsible NLP Research Checklist mapping (Sections A–E) |
| `docs/ARTIFACTS_AND_LICENSES.md` | Complete license, parameter-count, and intended-use summary for all models, datasets, and code |
| `docs/STATISTICAL_TESTS.md` | Complete exact McNemar & 10,000-draw bootstrap ledger backing Table 5 and expanded runs |
| `docs/SUPPLEMENTARY_TABLES.md` | Auxiliary controls: batch-size/parser audits, intermediate checkpoints, and split provenance |
| `results/` | Aggregated JSON result ledgers backing Tables 1–14 and Figures 1–6 |
| `src/core/` | Shared modules (`model_registry.py`, `eval_harness.py`, `initializers.py`, `calibration.py`, `delta_surgery.py`, `tokenizer_utils.py`, `experiment_utils.py`) |
| `src/exact_weight_and_nonmath.py` | Frozen 2x2 masking, Layer-0 collision audit, Korean/Turkish Q&A, selective rotation (Table 1, Table 5, App. C.1, Table 9B & 9D) |
| `src/hotpot_chat_masking.py` | Chat-templated HotpotQA frozen 2x2 masking under Mistral-32k (Table 1A, Table 5, Table 14B) |
| `src/zero_oracle_decollision.py` | Target-free `U_digit` de-collision controls on GSM8K and MGSM-zh (Appendix D.2, S5) |
| `src/cpt_bridge.py` | 50M strict-donor CPT and 10M matched-cosine initialized CPT (Table 12A–B) |
| `src/omp_and_hotpot_retention.py` | Iterative OMP-16, zero-overlap HotpotQA Expected Mass, mixed-class CPT (Tables 12C & 14B) |
| `src/fairness_mediation_and_phi4_cpt.py` | 5-initializer reverse swaps, Remove/Keep-$U$ mediation, Phi-4-mini CPT (Fig. 3, Tables 8C, 10C, 12D) |
| `src/normcap_dial_and_projdigit.py` | `NormCap`, target-free `ProjDigit` (0–5M CPT), random placebos, 4-token `[1,1,1,3]` & 500-item strict-donor format audits (Table 2, Tables 8C, 9C, 10C, 12E) |
| `src/phi4_projdigit_and_math500.py` | Narrow-cone `BaseC` vs. uncentered `ProjDigit` on Phi-4-mini & MATH-500 Expected Mass (Table 2, Tables 9C, 12E, 14A) |
| `src/fulltest_verification.py` | Full official GSM8K (`n=1,319`, batch 125) & scaled HotpotQA (`n=500`) verification (Tables 3C & 14B) |
| `src/table1_fullsets_verification.py` | Full official evaluation split $2\times2$ verification for all 5 subsampled Table 1A rows: GSM8K (`n=1,319` $\times$3 models), HotpotQA (`n=7,405`), and TyDiQA-Ar (`n=921`) (Table 4B) |
| `src/second_model_protective_mediation.py` | Protective $U_{\mathrm{const}}$ mediation on Llama-3.1 English words (`k=46`; Fig. 3b, Table 10C) |
| `src/zett_hypernetwork_audit.py` | Pretrained Llama-3-8B ZeTT hypernetwork audit & 1-to-1 diagnostic (Table 11) |
| `src/tydiqa_multilingual_audit.py` | Official TyDiQA-GoldP 2x2 masking & Expected Mass across Ar, Ru, Ko, Fi (Table 1A, Tables 6D & 14C) |
| `src/finnish_telugu_thai_audit.py` | Clean TyDiQA-Finnish, zero-mask Telugu negative control, MGSM-Thai non-numeric mask (Table 1A, Table 6D) |
| `src/industrial_cpt_scaling.py` | 3-seed 5M/2M CPT replications, 25M 95%-web vs. math-heavy scaling, 100M 1B scaling (Fig. 4b, Table 13A) |
| `src/opendomain_micro_cpt_and_mediation.py` | HotpotQA-500 brief prose training (Full & PEFT), `ProjL0`/`ProjEmb`, Arabic $U_{\mathrm{const}}$ mediation (Fig. 4a, Tables 10C, 11, 13B) |
| `src/extra_families_mbpp_and_latency.py` | Mistral-Nemo-12B & Qwen3-8B QA/Ar, executable MBPP-257, batched 96 GB GPU latency/VRAM (Table 1A, Tables 6D, 14C–D) |
| `src/python_mediation_arabic_cpt_and_mistral_zett.py` | Python HumanEval $U_{\mathrm{const}}$ mediation, Finnish retention, Arabic Wikipedia prose CPT, Mistral-7B ZeTT (Fig. 3b, Fig. 4a, Tables 10C, 11, 13B, 14C) |
| `src/frequency_controlled_exposure.py` | Native-tokenizer 2M prose control (`Nat.-Ctrl`) & 12.7x synthetic inventory exposure control (Table 13B–C) |
| `src/higher_embed_lr_ablation.py` | Higher $E_{\mathrm{in}}$ learning-rate ablation (`5x`, `10x`, 2-stage warmup, `ProjDigit` + `10x` LR; Table 2, Section 7.2, Table 13C) |
| `src/cosine_phase_transition.py` | Strictly matched 7-level cosine sign reversal (`0.071`–`0.95` + raw) (Llama-3.1 numbers vs. words) & OLMo-2 `k=10` random control (Fig. 3c, Table 10C–D) |
| `src/fp32_master_cpt_and_hygiene.py` | FP32 master-weight CPT precision control, zero-test-list full GSM8K (`n=1,319`), and MBPP-257 termination taxonomy (Section 7.2, Tables 3C, 13C, App. B.1 & D.5) |
| `src/cross_arch_swap_and_code_controls.py` | Second-model OLMo-2 matched-cosine sign reversal, FP32 10x LR & 5M causal component swaps, full donor $E_{\mathrm{in}}+W_U$ 5M CPT, and HumanEval `ProjASCII` (Tables 2, 10D, 11, 13C) |
| `src/make_figures.py` & `src/make_fig1_svg.py` | Vector figure generators reproducing Figures 1–6 from `results/` |
| `tests/smoke_test.py` | Fast CPU-only integrity, operator, and figure-generation smoke test |

## Reproducibility & Decontamination Protocol

- All calibration and continual pretraining streams are strictly disjoint from evaluation sets (0% substring overlap verified programmatically against HotpotQA, MATH-500, GSM8K, MBPP-257, and TyDiQA validation splits).
- Every paired statistical contrast locks prompts, token caps, answer parsers, and left-padded `bfloat16` batch sizes strictly identically.
- No third-party model weights or third-party benchmark datasets are redistributed in this repository; evaluation scripts load public checkpoints and benchmarks directly via Hugging Face identifiers (with optional local caches configured via `LOCAL_MODEL_CACHE_DIR` and `LOCAL_BENCH_DIR`). Continual-pretraining scripts read a user-staged decontaminated JSONL stream via `CPT_CORPUS_PATH` (built from public `HuggingFaceFW/fineweb-edu` and `meta-math/MetaMathQA`; see [docs/ARTIFACTS_AND_LICENSES.md](docs/ARTIFACTS_AND_LICENSES.md)). The optional forward diagnostic-gate parity arm in `src/omp_and_hotpot_retention.py` expects a fitted logistic gate checkpoint at `results/gate_checkpoints/frozen_gates.pt` (calibrated per Algorithm 1 and Appendix B.1 using `scikit-learn` $L_2$ logistic regression), and the 3-seed nucleus sampling control in Table 6A uses `Transformers` `generate(do_sample=True, temperature=0.6, top_p=0.9)` on the same frozen evaluation harness.

## Citation

If you find this work or codebase useful, please cite (see [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib)):

```bibtex
@article{notjustembeddings2026,
  title   = {Not Just Embeddings: How Tokenizer Transplantation Breaks Autoregressive Generation},
  author  = {{Not Just Embeddings Authors}},
  year    = {2026},
  url     = {https://github.com/Butyl-Sulfone/not-just-embeddings}
}
```

## License

This codebase and the newly created 60-item Korean and Turkish diagnostic probes (`data/korean_qa_60.json`, `data/turkish_qa_60.json`) are released under the [MIT License](LICENSE). Third-party checkpoints, datasets, and libraries remain subject to their respective upstream licenses ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
