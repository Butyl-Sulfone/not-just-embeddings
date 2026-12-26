"""Model ID resolver supporting optional local cache directories and HuggingFace Hub."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

LOCAL_FILES_ONLY: bool = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

LOCAL_CACHE_ROOTS = [
    Path(p) for p in os.environ.get("LOCAL_MODEL_CACHE_DIR", "").split(os.pathsep) if p
] + [
    Path.home() / ".cache" / "huggingface" / "local_models",
]

MODEL_ALIASES: Dict[str, str] = {
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama32_3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama32_1b": "meta-llama/Llama-3.2-1B-Instruct",
    "deepseek_r1_llama8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "olmo2_7b": "allenai/OLMo-2-1124-7B-Instruct",
    "phi4_14b": "microsoft/phi-4",
    "phi4_mini": "microsoft/Phi-4-mini-instruct",
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen25_coder_7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "qwen3_8b": "Qwen/Qwen3-8B",
    "mistral_v03": "mistralai/Mistral-7B-Instruct-v0.3",
    "mistral_nemo": "mistralai/Mistral-Nemo-Instruct-2407",
    "deepseek_coder": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "deepseek_coder_1.3b": "deepseek-ai/deepseek-coder-1.3b-instruct",
}


def resolve_model_id(model_id: str) -> str:
    """Resolve an alias or HuggingFace repo ID to a local cached path if present, else repo ID."""
    repo_id = MODEL_ALIASES.get(model_id, model_id)
    if Path(repo_id).exists():
        return str(Path(repo_id))
    short_name = repo_id.split("/")[-1]
    for root in LOCAL_CACHE_ROOTS:
        for cand in (root / short_name, root / repo_id.replace("/", "--")):
            if cand.exists():
                return str(cand)
    return repo_id
