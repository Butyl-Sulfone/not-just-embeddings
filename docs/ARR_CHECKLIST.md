# ARR January Responsible NLP Research Checklist Mapping

This document maps every item of the **ARR Responsible NLP Research Checklist (Sections A–E)** to its exact location in the paper, appendix, and anonymous artifact release for **"Not Just Embeddings: How Tokenizer Transplantation Breaks Autoregressive Generation"**.

---

## Section A: For Every Submission

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **A1** | Discuss potential risks and ethical concerns of the work | Yes | **Ethical Considerations** (p. 9, *Intended Use and Safety Risks*): notes retokenization-induced shifts in safety/refusal behavior (citing Wolf et al., 2026) and uncalibrated numeric gate formats requiring deterministic validation in production. |
| **A2** | Discuss limitations of the work | Yes | **Limitations** (p. 9, three structured paragraphs): model scale (1B–14B) & training horizon (up to 100M tokens), operating regimes of `ProjDigit`/Expected Mass/full `E_in+W_U` swaps, diagnostic gate format scope, circuit granularity, and single-GPU vs. sharded serving topology. |
| **A3** | Report computational budget, hardware, and software versions | Yes | **Ethical Considerations** (p. 9, *Compute, Reproducibility, and AI Assistance*), **Appendix B.1** (compute ledger: single NVIDIA RTX PRO 6000 96 GB GPU, ~130 GPU-hours total; PyTorch 2.8.0+cu128, Transformers 4.57.6), `README.md`, and `requirements.txt`. |

---

## Section B: Did You Use or Create Scientific Artifacts?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **B1** | Cite creators of all used artifacts (models, datasets, tools) | Yes | **Section 4**, **Ethical Considerations** (p. 9), **Appendix B.1** (Tables 3–4), **References** (68 bibitems), and `docs/ARTIFACTS_AND_LICENSES.md`. |
| **B2** | Discuss licenses and terms of use for existing & created artifacts | Yes | **Ethical Considerations** (p. 9, *Artifacts, Licenses, Data Hygiene, and Oversight*), **Appendix B.1**, `LICENSE` (MIT License for all original code, ledgers, and probes), and `docs/ARTIFACTS_AND_LICENSES.md` (per-checkpoint and per-dataset license table). |
| **B3** | Confirm use of existing artifacts is consistent with intended use, and specify intended use of created artifacts | Yes | **Ethical Considerations** (p. 9) and `docs/ARTIFACTS_AND_LICENSES.md` (Section 1 & Section 2: strictly non-commercial academic evaluation matching upstream licenses; newly released diagnostics & probes intended for tokenizer-transplantation evaluation). |
| **B4** | Document personal/offensive content checks and anonymization for data | Yes | **Ethical Considerations** (p. 9) & `docs/ARTIFACTS_AND_LICENSES.md` (Section 1): no new web scraping or PII collection; upstream curation/filtering relied upon for public datasets with zero third-party redistribution; all 120 newly created Korean/Turkish Q&A probe items manually verified item-by-item for zero PII and zero offensive content. |
| **B5** | Document documentation of artifacts (domains, languages, linguistic phenomena, data splits, stats) | Yes | **Section 4**, **Appendix B.1** (Tables 3–4: all 8 languages—English, Chinese, Arabic, Russian, Finnish, Korean, Turkish, Thai—plus Telugu negative control and Python code; exact split indices, decontamination rules, full official split verifications in Tables 3C & 4B), `docs/SUPPLEMENTARY_TABLES.md` (Section S4), and `data/{korean,turkish}_qa_60.json`. |
| **B6** | Document artifact release (code/data) and verification | Yes | Anonymous repository (`https://anonymous.4open.science/r/not-just-embeddings`) containing all 33 Python modules in `src/`, 20 aggregated result JSONs in `results/`, both 60-item diagnostic probes in `data/`, figure generators, and automated CPU smoke test (`tests/smoke_test.py`). |

---

## Section C: Did You Run Computational Experiments?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **C1** | Report number of parameters for each model, compute infrastructure, and total compute budget | Yes | **Ethical Considerations** (p. 9), **Appendix B.1** (Table 4: exact parameter counts for all 12 base checkpoints from 1B to 14B plus ~0.7B–1B ZeTT hypernetworks; single RTX PRO 6000 96 GB GPU; ~130 GPU-hours total), `README.md`, and `docs/ARTIFACTS_AND_LICENSES.md`. |
| **C2** | Report experimental setup, hyperparameters, search bounds, and validation criteria | Yes | **Section 4**, **Ethical Considerations** (p. 9: zero test-set tuning; gate thresholds calibrated strictly on disjoint GSM8K train `[0:300]` / val `[300:500]`), **Appendix B.1** (optimizer, LR schedules, batch sizes, token caps, decontamination rules), **Appendix C.2** (Algorithm 1), and `docs/SUPPLEMENTARY_TABLES.md`. |
| **C3** | Report descriptive statistics, uncertainty/variance across seeds, and statistical significance tests | Yes | **Ethical Considerations** (p. 9), **Appendix B.1** (Table 4B: full official split exact McNemar tests across GSM8K, HotpotQA `n=7,405`, and TyDiQA-Ar `n=921`), **Appendix B.2** (Table 5: all 37 primary exact two-sided McNemar contrasts with discordant `W--L` counts, 10,000-draw paired bootstrap 95% CIs, and Holm–Bonferroni `p_Holm <= 0.019`), multi-seed rotation & CPT SD/min–max ranges (Tables 9, 10, 13A), and `docs/STATISTICAL_TESTS.md`. |
| **C4** | Report exact packages, versions, and implementations for metrics and preprocessing | Yes | **Ethical Considerations** (p. 9), **Appendix B.1**, `README.md`, and `requirements.txt`: custom deterministic Python evaluators (`src/core/eval_harness.py`, `src/tydiqa_multilingual_audit.py`, `src/table1_fullsets_verification.py`) with zero external NLTK, spaCy, or ROUGE dependencies. |

---

## Section D: Did You Use Human Annotators or Human Subjects?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **D1–D5** | Crowdsourcing instructions, IRB/ethics review, participant risk, payment, annotator demographics | N/A | Explicitly stated in **Ethical Considerations** (p. 9): no human subjects, paid crowdworkers, or external annotators participated; the 120 Korean/Turkish probe items were drafted by the authors with LLM assistance and verified item-by-item by the authors. |

---

## Section E: Did You Use AI Assistants?

| Item | Requirement | Status | Exact Paper / Repository Location |
|---|---|---|---|
| **E1** | Disclose use of AI assistants for coding, writing, or data creation | Yes | Explicitly disclosed in **Ethical Considerations** (p. 9, *Compute, Reproducibility, and AI Assistance*): generative AI assistants supported experiment scripting, initial probe drafting, and language polishing, with every experiment, statistical contrast, probe item, and citation independently verified by the authors against reproducible scripts, raw logs, and official sources. |
