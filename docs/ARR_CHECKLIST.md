# ARR Responsible NLP Research Checklist Mapping

This document maps every item of the **ARR Responsible NLP Research Checklist (Sections A–E)** to its exact location in **"Not Just Embeddings: Diagnosing and Repairing Autoregressive Tokenizer-Swap Failures"** and this repository.

---

## Section A: For Every Submission

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **A1** | Discuss potential risks and ethical concerns of the work | Yes | **Ethical Considerations** (p. 9): discusses safety/refusal shifts from tokenizer, embedding, or output-head edits (citing Wolf et al., 2026) and recommends safety re-audits prior to non-academic deployment. |
| **A2** | Discuss limitations of the work | Yes | **Limitations** (p. 9): explicitly scopes model coverage (1B–14B), calibration horizons (2.46M–25M tokens), extreme vocabulary turnover failure boundary (Mistral-7B SP32k to Llama-3.1 BPE128k, 77.3% turnover), Finer-Split seed variance on GSM8K vs. ULD, fixed-checkpoint vs. seed-variance intervals, 0.5% routing heuristic, and wall-clock overhead on Coarser-Merge. |
| **A3** | Report computational budget, hardware, and software versions | Yes | **Appendix A.1** (single NVIDIA RTX PRO 6000 96 GB GPU, Python 3.11, PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.6), **Appendix D** (Table 35 exact GPU-minute runtimes per method), `README.md`, and `requirements.txt`. |

---

## Section B: Did You Use or Create Scientific Artifacts?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **B1** | Cite creators of all used artifacts (models, datasets, tools) | Yes | **Section 2**, **Appendix A.1** (Table 4), **References**, and `docs/ARTIFACTS_AND_LICENSES.md`. |
| **B2** | Discuss licenses and terms of use for existing & created artifacts | Yes | **Ethical Considerations** (p. 9), **Appendix A.1**, `LICENSE` (MIT License for all original code, ledgers, and probes), and `docs/ARTIFACTS_AND_LICENSES.md`. |
| **B3** | Confirm use of existing artifacts is consistent with intended use, and specify intended use of created artifacts | Yes | **Ethical Considerations** (p. 9) and `docs/ARTIFACTS_AND_LICENSES.md` (strictly academic evaluation consistent with upstream licenses; newly released diagnostics, probes, and LOOP-Align codebase intended for tokenizer-transfer research). |
| **B4** | Document personal/offensive content checks and anonymization for data | Yes | **Ethical Considerations** (p. 9) & `docs/ARTIFACTS_AND_LICENSES.md`: no new web scraping or PII collection; all 120 newly created Korean and Turkish diagnostic probe items verified item-by-item by the authors for zero PII or offensive content. |
| **B5** | Document artifacts (domains, languages, linguistic phenomena, data splits, stats) | Yes | **Section 2**, **Appendix A.1** (Tables 4–6: 12 models across 8 series, 9 public benchmarks + ARC-Challenge prompt-prefix filter, 8 languages + Telugu control + Python code, exact decontamination rules), **Appendix D** (Tables 21–35), and `data/{korean,turkish}_qa_60.json`. |
| **B6** | Document artifact release (code/data) and verification | Yes | Repository containing all 33 diagnostic modules in `src/`, the full `loop_align/` repair package and `experiments/` drivers, `scripts/compute_real_stats.py`, aggregated JSON ledgers in `results/` and `results/loop_align/`, 60-item Korean/Turkish probes + `diagnostic_holm_family.csv` in `data/`, figure generators, and automated CPU smoke test (`tests/smoke_test.py`). |

---

## Section C: Did You Run Computational Experiments?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **C1** | Report number of parameters for each model, compute infrastructure, and total compute budget | Yes | **Appendix A.1** (Table 4: all 12 base checkpoints from 1B to 14B plus ZeTT hypernetworks; single RTX PRO 6000 96 GB GPU), **Appendix D** (Table 35 exact runtimes), `README.md`, and `docs/ARTIFACTS_AND_LICENSES.md`. |
| **C2** | Report experimental setup, hyperparameters, search bounds, and validation criteria | Yes | **Section 2** (Table 1 protocol separation), **Appendix A.1** (Table 5 protocol manifest), **Appendix D** (Tables 33–35 exact vocabulary partition, LOOP-Align hyperparameters, and baseline trainable scopes/adaptations). |
| **C3** | Report descriptive statistics, uncertainty/variance across seeds, and statistical significance tests | Yes | **Appendix A.2** (Tables 7–8: all 37 primary diagnostic contrasts passing Holm–Bonferroni `p_Holm <= 0.019`, `data/diagnostic_holm_family.csv`), **Section 6.2 & Appendix D** (Table 3A inline 3-seed paired deltas + Table 29 paired three-seed replications + Tables 30–32 exact two-sided McNemar $p$-values, 10,000-draw paired percentile bootstrap 95% CIs, and task-stratified/cluster bootstraps via `scripts/compute_real_stats.py`). |
| **C4** | Report exact packages, versions, and implementations for metrics and preprocessing | Yes | **Appendix A.1**, **Appendix D**, `README.md`, and `requirements.txt`: custom deterministic Python evaluators (`src/core/eval_harness.py`, `experiments/acl_benchmarks.py`) with zero external NLTK, spaCy, or ROUGE dependencies. |

---

## Section D: Did You Use Human Annotators or Human Subjects?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **D1–D5** | Crowdsourcing instructions, IRB/ethics review, participant risk, payment, annotator demographics | N/A | Explicitly stated in **Ethical Considerations** (p. 9): no human subjects, private user data, or crowdworkers were involved. |

---

## Section E: Did You Use AI Assistants?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **E1** | Disclose use of AI assistants for coding, writing, or data creation | Yes | Explicitly disclosed in **Ethical Considerations** (p. 9): generative AI assisted with engineering scripts and language polishing, with all experimental runs, statistical tests, and citations verified by the authors against scripts, logs, and primary sources. |
