# Artifacts, Licenses, and Intended-Use Ledger

This document summarizes every pretrained checkpoint, external dataset, software package, and newly created artifact used in **"Not Just Embeddings: Diagnosing and Repairing Autoregressive Tokenizer-Swap Failures"**. We redistribute **no** third-party model weights or third-party benchmark splits.

## 1. Released Original Artifacts (MIT License)

| Artifact | Location | Size / Scope | License | Intended Use |
|---|---|---|---|---|
| Diagnostic Suite Codebase | `src/`, `tests/` | 33 Python modules in `src/` + CPU smoke test | MIT License | Research diagnostics for autoregressive tokenizer transfer |
| LOOP-Align Repair Package & Runners | `loop_align/`, `experiments/`, `scripts/` | 6 core library modules + 7 end-to-end/mechanism runners + stats verifier | MIT License | Low-budget fixed-vocabulary tokenizer adaptation & causal verification |
| Korean Polite Q&A Probe | `data/korean_qa_60.json` | 60 everyday general-knowledge items (Korean) | MIT License | Diagnostic probe for Hangul multi-syllable suffix stopping |
| Turkish Morphology & Factual Q&A Probe | `data/turkish_qa_60.json` | 40 factual + 20 inflected items (Turkish) | MIT License | Diagnostic probe for diacritic & agglutinative suffix stopping |
| Complete Statistical & Result Ledgers | `data/diagnostic_holm_family.csv`, `results/` | 37 Holm–Bonferroni tests + 20 diagnostic JSONs + LOOP-Align & C1/C2/C3 per-item ledgers | MIT License | Independently reproducing all tables, McNemar/bootstrap tests, and figures |

Both newly created Q&A probes were authored by the writers and manually verified item-by-item for factual unambiguity, zero personally identifying information (PII), and zero offensive content. No human subjects or paid crowdworkers participated. For existing public benchmarks and corpora listed below, we conduct no new web scraping or personal-data collection, rely on upstream curation and PII/safety filtering, and redistribute zero third-party text.

## 2. Pretrained Open-Weight Checkpoints & Hypernetworks

All checkpoints were used strictly for non-commercial academic evaluation consistent with their original licenses:

| Model / Artifact | Hugging Face ID | Params | License |
|---|---|---|---|
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | 8B | Llama 3 Community License |
| Llama-3.2-3B-Instruct | `meta-llama/Llama-3.2-3B-Instruct` | 3B | Llama 3 Community License |
| Llama-3.2-1B-Instruct | `meta-llama/Llama-3.2-1B-Instruct` | 1B | Llama 3 Community License |
| DeepSeek-R1-Distill-Llama-8B | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | 8B | MIT License (Llama 3.1 derivative) |
| OLMo-2-1124-7B-Instruct | `allenai/OLMo-2-1124-7B-Instruct` | 7B | Apache 2.0 |
| Phi-4 | `microsoft/phi-4` | 14B | MIT License |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` | 3.8B | MIT License |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | 7B | Apache 2.0 |
| Qwen2.5-Coder-7B-Instruct | `Qwen/Qwen2.5-Coder-7B-Instruct` | 7B | Apache 2.0 |
| Qwen3-8B | `Qwen/Qwen3-8B` | 8B | Apache 2.0 |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | 7B | Apache 2.0 |
| Mistral-Nemo-Instruct-2407 | `mistralai/Mistral-Nemo-Instruct-2407` | 12B | Apache 2.0 |
| DeepSeek-Coder Tokenizer | `deepseek-ai/deepseek-coder-6.7b-instruct` (shared vocab) | Tokenizer only | DeepSeek Model License (code MIT) |
| ZeTT Llama-3 Hypernetwork | `benjamin/zett-hypernetwork-Meta-Llama-3-8B-experimental` | ~1B | Llama 3 Community License (upstream base) |
| ZeTT Mistral Hypernetwork | `benjamin/zett-hypernetwork-multilingual-Mistral-7B-v0.1` | ~0.7B | Apache 2.0 (upstream base) |

## 3. Public Evaluation Benchmarks & Training Corpora

| Dataset | Source / Split Used | License |
|---|---|---|
| GSM8K | `openai/gsm8k` (`train[0:500]` cal., `test` 1,319 eval) | MIT License |
| SVAMP | `ChilleD/SVAMP` (`test`, 1,000 items) | MIT License |
| MATH-500 | `HuggingFaceH4/MATH-500` (`test[0:200]`) | MIT License |
| MMLU | `cais/mmlu` (`test`, all 57 subjects, 14,042 items) | MIT License |
| HumanEval | `openai/openai_humaneval` (`test`, 164 items) | MIT License |
| MBPP (Sanitized) | `google-research-datasets/mbpp` (`train` cal., `test` 257 items) | CC BY 4.0 |
| MGSM (zh, th) | `juletxara/mgsm` (`test`, 250 items each) | CC BY 4.0 (upstream) / CC BY-SA 4.0 (HF) |
| TyDiQA-GoldP | `google-research-datasets/tydiqa` (`train` cal., `validation` 250/lang & full Arabic 921) | Apache 2.0 |
| HotpotQA | `hotpotqa/hotpot_qa` (`distractor` validation, 150, 500, & full 7,405) | CC BY-SA 4.0 |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` (decontaminated training prose streams) | ODC-By 1.0 |
| MetaMathQA | `meta-math/MetaMathQA` (`train`, decontaminated math calibration stream) | MIT License |
| Arabic Wikipedia Prose | `google-research-datasets/tydiqa` (`secondary_task`, disjoint `train` Wikipedia passages) | Apache 2.0 (TyDiQA) / CC BY-SA 4.0 (Wikipedia) |
| ARC-Challenge | `allenai/ai2_arc` (calibration prompt-prefix filtering & diagnostic retention slice only) | CC BY-SA 4.0 |
| Python Standard Library Snippets | Python stdlib source modules (diagnostic code controls only; excluded from Finer-Split & Coarser-Merge) | PSF License |

## 4. Core Software Stack

- **Python 3.11+** (PSF License)
- **PyTorch 2.8.0+cu128** (BSD-3-Clause)
- **Hugging Face Transformers 4.57.6**, **Datasets**, **Accelerate**, & **Safetensors** (Apache 2.0)
- **NumPy**, **SciPy**, & **scikit-learn** (BSD-3-Clause)
- **Matplotlib** (PSF-based)
- **SentencePiece** (Apache 2.0)
- **tiktoken** (MIT License)
