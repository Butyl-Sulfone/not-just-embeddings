# Not Just Embeddings: Diagnosing and Repairing Autoregressive Tokenizer-Swap Failures

[![CI](https://github.com/Butyl-Sulfone/not-just-embeddings/actions/workflows/ci.yml/badge.svg)](https://github.com/Butyl-Sulfone/not-just-embeddings/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-informational.svg)](requirements.txt)

Official code, **LOOP-Align** repair package, diagnostic probes, aggregated result ledgers, standalone statistical verification scripts, and publication figure generators for **"Not Just Embeddings: Diagnosing and Repairing Autoregressive Tokenizer-Swap Failures"**.

## Quick Verification (CPU Only, < 15 Seconds)

Install dependencies and run the CPU-only smoke test (verifies syntax, AST local-import resolution across `src/`, `loop_align/`, `experiments/`, and `scripts/`, JSON ledger integrity, deterministic math invariants including `ProjDigit`/`BaseC`/`NormCap`/smooth norm cap $\mathcal{C}_\gamma$/Gram-preserving rotation/strict-extension prefix posterior $Q_D$, exact paired statistical recomputation, and vector figure regeneration):

```bash
pip install -r requirements.txt
python3 tests/smoke_test.py
```

To independently recompute every exact two-sided McNemar test, 10,000-draw paired percentile bootstrap 95% CI, task-stratified macro-average bootstrap, and 3-seed paired delta reported in Appendix Tables 30–32 directly from per-item binary `hits` ledgers on CPU:

```bash
python3 scripts/compute_real_stats.py
```

To regenerate all vector figures on CPU directly into `figures/`:

```bash
python3 src/make_fig1_svg.py --svg-only --output-dir figures
python3 src/make_figures.py --output-dir figures
FIG_OUT_DIR=figures python3 src/make_repair_figures.py
```

## Five Spotlight Causal Interventions (Direct Entry Points)

| Flagship Intervention | Paper Reference | Runnable Script |
|---|---|---|
| Equal-length shifted-boundary copying (`[1,1,1,3]` vs. `[3,1,1,1]`) | Section 3, Fig. 2a, Table 9B | `src/normcap_dial_and_projdigit.py` |
| Target-matched Haar orthogonal rotation & sign-reversal decoupling | Section 4.2, Fig. 3b–c, Tables 14–16 | `src/cosine_phase_transition.py`, `experiments/run_c1_c2_oral_mechanisms.py` |
| Direct Layer-0 activation-level causal mediation | Section 4.2, App. C.2, Table 16, Fig. 6 | `experiments/run_c1_c2_oral_mechanisms.py` |
| Locked-exposure swaps & output norm capping | Section 4.1, Fig. 3a, Tables 12–13 | `src/fairness_mediation_and_phi4_cpt.py`, `src/normcap_dial_and_projdigit.py` |
| LOOP-Align two-stage repair, soft-posterior fallback audit & compute-matched controls | Section 6, Table 3, App. D | `experiments/run_v2_suite.py`, `experiments/run_p2a_prefix_ablation.py`, `experiments/run_c1_continuation_probe.py` |

## Compute & Software Environment (Reproducibility Specification)

All GPU experiments were executed on a single NVIDIA RTX PRO 6000 (96 GB VRAM) GPU.

| Component | Version / Specification |
|---|---|
| Python | 3.11+ |
| PyTorch | `2.8.0+cu128` (CUDA 12.8, scaled dot-product attention) |
| Hugging Face Transformers | `4.57.6` |
| Numerical & ML Libraries | `datasets >= 2.19.0, < 4.0.0`, `numpy >= 1.26.0, < 3.0.0`, `scipy >= 1.13.0, < 2.0.0`, `scikit-learn >= 1.5.0, < 2.0.0`, `matplotlib >= 3.9.0, < 4.0.0`, `accelerate >= 1.0.0`, `safetensors >= 0.4.5`, `sentencepiece >= 0.2.0`, `tiktoken >= 0.7.0` |
| Precision, Decoding & Evaluators | Model weights in `bfloat16`; diagnostic gate scoring, LOOP-Align Stage 1, and embedding master weights in `float32`; deterministic greedy decoding (`do_sample=False`) plus 3-seed nucleus sampling control (`T=0.6`, `top_p=0.9`); custom deterministic Python evaluators with zero external NLTK/spaCy/ROUGE dependencies |
| Seeds & Statistics | Diagnostic rotations & CPT controls use seeds `2027`–`2031`; alignment runs use default seed `42` plus paired 3-seed replications across seeds `42`, `2029`, and `2030`; 37 primary diagnostic contrasts pass Holm–Bonferroni correction (`data/diagnostic_holm_family.csv`); validation contrasts report exact two-sided McNemar $p$-values alongside 10,000-draw paired percentile bootstrap 95% CIs (`seed=2027`) and task-stratified macro-average bootstraps (`scripts/compute_real_stats.py`) |

See [docs/ARTIFACTS_AND_LICENSES.md](docs/ARTIFACTS_AND_LICENSES.md) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the complete license, model size, and intended-use ledger across all 12 open-weight checkpoints, benchmarks, and released artifacts.

## Repository Layout & Paper Mapping

| Path | Contents & Paper Reference |
|---|---|
| `loop_align/` | Core **LOOP-Align** library (`alignment.py`, `composer.py`, `losses.py`, `trainer.py`, `baselines.py`) implementing UTF-8 byte-span alignment, frozen order-aware attention synthesis, smooth norm cap $\mathcal{C}_\gamma$, strict-extension prefix posterior $Q_D$, and boundary-layer distillation (Section 6, Algorithm 1, App. D) |
| `experiments/run_v2_suite.py` | End-to-end Full-Donor Bidirectional (Finer-Split & Coarser-Merge), Zero-Oracle, tied-embedding, extreme-turnover, scaling, multilingual mixed, and compute-matched LoRA-CE suites (Table 3, App. Tables 21–29) |
| `experiments/run_p2a_prefix_ablation.py` | Exact 82,368-position fallback audit & zero-fallback soft posterior vs. matched-position hard-CE control (App. Table 23) |
| `experiments/run_c1_continuation_probe.py` | Direct mid-number continuation mass $P(\mathcal{D}\mid h)$, conditional ranking, strict-prefix KL, and extra-digit probe (Fig. 4b, App. Table 22) |
| `experiments/run_astra_abcde.py` | Static initializer full-donor audit, Finer-Split objective factorial, 5M FP32 layer-group weight swaps, and decoding-cap truncation checks (Fig. 4a, App. Tables 13, 19, 25) |
| `experiments/run_c1_c2_oral_mechanisms.py` | Controlled collision-severity vs. constituent-subspace 2x2 decoupling and direct Layer-0 activation-level causal mediation (Section 4.2, App. C.2, Table 16) |
| `experiments/pilot_01_fullswap_and_split.py` & `acl_benchmarks.py` | Shared tokenizer bridge, calibration loader, and deterministic GSM8K, HotpotQA, MMLU, MGSM, TyDiQA, and HumanEval evaluators |
| `scripts/compute_real_stats.py` | Standalone CPU verifier reproducing all exact McNemar counts, $p$-values, 10k bootstrap CIs, and 3-seed paired deltas in App. Tables 30–32 |
| `data/` | Released MIT-licensed 60-item Korean & Turkish diagnostic probes (`korean_qa_60.json`, `turkish_qa_60.json`) plus `diagnostic_holm_family.csv` (all 37 Holm–Bonferroni tests) |
| `src/` & `src/core/` | Complete 33-module diagnostic suite (frozen 2x2 masking, equal-length boundary controls, late-MLP patching, locked exposure, norm capping, matched-cosine rotations, ZeTT hypernetwork audits, 1M–100M CPT controls) and figure generators |
| `results/` & `results/loop_align/` | Complete aggregated JSON ledgers with per-item binary `hits` backing all diagnostic and repair tables and figures |
| `docs/` | `ARR_CHECKLIST.md`, `ARTIFACTS_AND_LICENSES.md`, `STATISTICAL_TESTS.md`, and `SUPPLEMENTARY_TABLES.md` |
| `tests/smoke_test.py` | Automated CPU-only syntax, import, ledger, math-invariant, stats, and figure smoke test |

## Reproducibility & Decontamination Protocol

- No evaluation answers are included in calibration; our corpus builder applies targeted whitespace-normalized, lowercased 80-character prompt-prefix filtering against GSM8K, MATH-500, ARC-Challenge, MGSM-en, and MGSM-zh (plus strict word-boundary regex and donor token-ID filtering for the 200 held-out Zero-Oracle three-digit numbers).
- Every paired contrast locks prompts, token caps, answer parsers, and left-padded `bfloat16` batch sizes strictly identically.
- No third-party model weights or third-party benchmark datasets are redistributed; scripts resolve public Hugging Face identifiers directly (with optional offline caches via `LOCAL_MODEL_CACHE_DIR`, `LOCAL_BENCH_DIR`, and `CPT_CORPUS_DIR`).

## Citation

If you find this work or codebase useful, please cite (see [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib)):

```bibtex
@article{notjustembeddings2027,
  title   = {Not Just Embeddings: Diagnosing and Repairing Autoregressive Tokenizer-Swap Failures},
  author  = {{Not Just Embeddings Authors}},
  year    = {2027},
  url     = {https://github.com/Butyl-Sulfone/not-just-embeddings}
}
```

## License

This codebase, aggregated ledgers, and the newly created 60-item Korean and Turkish diagnostic probes (`data/korean_qa_60.json`, `data/turkish_qa_60.json`) are released under the [MIT License](LICENSE). Third-party checkpoints, datasets, and libraries remain subject to their respective upstream licenses ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
