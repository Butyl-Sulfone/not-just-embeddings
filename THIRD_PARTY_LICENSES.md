# Third-Party Licenses & Attribution

This repository releases **only** original code (`src/`, `tests/`), newly constructed 60-item Korean and Turkish diagnostic Q&A probes (`data/korean_qa_60.json`, `data/turkish_qa_60.json`), aggregated metric ledgers (`results/*.json`), and documentation (`docs/`) under the [MIT License](LICENSE).

No third-party pretrained model weights or third-party benchmark datasets are redistributed in this repository. All external checkpoints, datasets, and libraries referenced by the evaluation scripts remain governed by their respective upstream licenses:

## Pretrained Checkpoints & Hypernetworks

| Artifact | Hugging Face Identifier | License |
|---|---|---|
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | Llama 3 Community License |
| Llama-3.2-3B-Instruct | `meta-llama/Llama-3.2-3B-Instruct` | Llama 3 Community License |
| Llama-3.2-1B-Instruct | `meta-llama/Llama-3.2-1B-Instruct` | Llama 3 Community License |
| DeepSeek-R1-Distill-Llama-8B | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | MIT License (Llama 3.1 derivative) |
| OLMo-2-1124-7B-Instruct | `allenai/OLMo-2-1124-7B-Instruct` | Apache License 2.0 |
| Phi-4 | `microsoft/phi-4` | MIT License |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` | MIT License |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | Apache License 2.0 |
| Qwen2.5-Coder-7B-Instruct | `Qwen/Qwen2.5-Coder-7B-Instruct` | Apache License 2.0 |
| Qwen3-8B | `Qwen/Qwen3-8B` | Apache License 2.0 |
| Mistral-7B-Instruct-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | Apache License 2.0 |
| Mistral-Nemo-Instruct-2407 | `mistralai/Mistral-Nemo-Instruct-2407` | Apache License 2.0 |
| DeepSeek-Coder Tokenizer | `deepseek-ai/deepseek-coder-6.7b-instruct` / `1.3b-instruct` | DeepSeek Model License (code MIT) |
| ZeTT Llama-3 Hypernetwork | `benjamin/zett-hypernetwork-Meta-Llama-3-8B-experimental` | Llama 3 Community License (upstream base) |
| ZeTT Mistral Hypernetwork | `benjamin/zett-hypernetwork-multilingual-Mistral-7B-v0.1` | Apache License 2.0 (upstream base) |

## Public Benchmarks & Corpora

| Dataset | Source | License |
|---|---|---|
| GSM8K | `openai/gsm8k` | MIT License |
| SVAMP | `ChilleD/SVAMP` | MIT License |
| MATH-500 | `HuggingFaceH4/MATH-500` | MIT License |
| HumanEval | `openai/openai_humaneval` | MIT License |
| MBPP (Sanitized) | `google-research-datasets/mbpp` | CC BY 4.0 |
| MGSM (zh, th) | `juletxara/mgsm` | CC BY 4.0 (upstream) / CC BY-SA 4.0 (HF) |
| TyDiQA-GoldP (incl. disjoint Arabic Wikipedia `train` contexts) | `google-research-datasets/tydiqa` | Apache License 2.0 (TyDiQA) / CC BY-SA 4.0 (Wikipedia) |
| HotpotQA | `hotpotqa/hotpot_qa` | CC BY-SA 4.0 |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | ODC-By 1.0 |
| MetaMathQA | `meta-math/MetaMathQA` | MIT License |
| ARC-Challenge | `allenai/ai2_arc` | CC BY-SA 4.0 |
| Python Standard Library Snippets | Python stdlib source modules (calibration slice) | PSF License |

## Core Software Dependencies

- **Python 3.11+**: PSF License
- **PyTorch** (`torch`): BSD-3-Clause
- **Hugging Face Transformers, Datasets, Accelerate, Safetensors**: Apache License 2.0
- **NumPy, SciPy, scikit-learn**: BSD-3-Clause
- **Matplotlib**: PSF-based License
- **SentencePiece**: Apache License 2.0
- **tiktoken**: MIT License

See [docs/ARTIFACTS_AND_LICENSES.md](docs/ARTIFACTS_AND_LICENSES.md) for split details, parameter counts, and intended-use documentation.
