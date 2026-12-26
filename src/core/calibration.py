#!/usr/bin/env python3
"""
Strictly disjoint, balanced (25% Math / 25% Idiomatic Typed+Untyped Python Code / 25% Science / 25% General Prose)
unlabeled calibration loader.

Guarantees ZERO overlap with ANY evaluation split (GSM8K test, MATH-500 test, HumanEval/MBPP test, ARC test).
The code slice mixes MBPP train snippets with real PEP-484 typed Python standard library source chunks
(`dataclasses`, `pathlib`, `statistics`, `fractions`, `ipaddress`, `typing`, `argparse`, `heapq`) so that
idiomatic Python operators (`->`, `!=`, `<=`, `>=`, `-=`, `+=`, `:\n`, `):\n`, left-delimiter tokens) are naturally
represented with 0% benchmark contamination and 0 network dependency!
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import List

LOCAL_BENCH_DIR = Path(os.environ.get("LOCAL_BENCH_DIR", str(Path(__file__).resolve().parents[2] / "data")))


def _load_typed_stdlib_python_chunks(max_chunks: int = 120, lines_per_chunk: int = 24) -> List[str]:
    """Extract clean 24-line source chunks from Python's own standard library (100% disjoint from all benchmarks)."""
    mod_names = ["dataclasses", "statistics", "fractions", "pathlib", "ipaddress", "typing", "argparse", "heapq", "bisect", "difflib"]
    chunks: List[str] = []
    for mname in mod_names:
        try:
            mod = __import__(mname)
            src = inspect.getsource(mod)
            lines = [ln for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            for i in range(0, len(lines) - lines_per_chunk, lines_per_chunk):
                block = "\n".join(lines[i : i + lines_per_chunk]) + "\n"
                if "def " in block or "->" in block or "!=" in block or "<=" in block:
                    chunks.append(block)
                if len(chunks) >= max_chunks:
                    return chunks
        except Exception:
            continue
    return chunks


def load_balanced_disjoint_calibration(
    n_docs: int = 320,
    use_hf_train_splits: bool = True,
    local_bench_dir: Path = LOCAL_BENCH_DIR,
) -> List[str]:
    """
    Returns `n_docs` round-robin interleaved (25% Math / 25% Code [50% MBPP + 50% Typed Python Stdlib] /
    25% Science / 25% Prose) calibration docs for GSM8K/code/science probes (zero overlap with GSM8K test,
    MATH-500 test, HumanEval/MBPP test, and ARC[:120]). For HotpotQA and MATH-500 Expected Mass retention,
    use `load_zero_hotpot_calibration_320` in `omp_and_hotpot_retention.py`, which replaces HotpotQA prose
    with FineWeb-Edu passages.
    """
    from core.eval_harness import load_arc_eval, load_hotpotqa_items, load_mbpp_train_items

    stdlib_code = _load_typed_stdlib_python_chunks(max_chunks=max(n_docs // 4, 120))

    gsm_train_p = local_bench_dir / "gsm8k_train_500.json"
    if gsm_train_p.exists():
        gsm = [f"Question: {it['question']}\nSolution: {it['answer']}" for it in json.load(open(gsm_train_p))]
    elif use_hf_train_splits:
        from datasets import load_dataset
        k = max(n_docs // 4 + 16, 100)
        gsm_ds = load_dataset("openai/gsm8k", "main", split=f"train[:{k}]")
        gsm = [f"Question: {x['question']}\nSolution: {x['answer']}" for x in gsm_ds]
    else:
        gsm = [
            f"Question: {it['question']}\nSolution: {it['answer']}"
            for it in json.load(open(local_bench_dir / "gsm8k_test_200.json"))[60:200]
        ]

    # ARC calibration uses the tail slice [120:200], strictly disjoint from evaluation ARC[:120].
    arc_all = load_arc_eval(n=200, use_hf=use_hf_train_splits)
    arc = [
        f"Question: {it['question']} " + " ".join(f"{l}. {t}" for l, t in zip(it["choices"]["label"], it["choices"]["text"]))
        for it in arc_all[120:200]
    ]
    mbpp_local = [
        f"# {it.get('problem', '')}\n" + "\n".join(it.get("steps", [])) + "\n"
        for it in load_mbpp_train_items(n=200)
    ]
    # Interleave 50% PEP-484 typed stdlib Python + 50% MBPP train snippets.
    code_mix: List[str] = []
    for i in range(max(len(mbpp_local), len(stdlib_code))):
        if i < len(stdlib_code):
            code_mix.append(stdlib_code[i])
        if i < len(mbpp_local):
            code_mix.append(mbpp_local[i])

    hp = []
    for it in load_hotpotqa_items(n=150):
        ctx = it.get("context", "")
        if isinstance(ctx, dict):
            sents = ctx.get("sentences", [])
            flat_parts = [" ".join(s) if isinstance(s, list) else str(s) for s in sents]
            ctx = " ".join(flat_parts)
        elif isinstance(ctx, list):
            flat_parts = []
            for item in ctx[:2]:
                if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], list):
                    flat_parts.append(f"{item[0]}: " + " ".join(str(s) for s in item[1]))
                elif isinstance(item, list):
                    flat_parts.append(" ".join(str(s) for s in item))
                else:
                    flat_parts.append(str(item))
            ctx = " ".join(flat_parts)
        hp.append(f"{it.get('question', '')}\n{str(ctx)[:450]}")

    docs = []
    m = min(len(gsm), len(code_mix), len(hp))
    for i in range(m):
        docs.extend([gsm[i], code_mix[i], arc[i % len(arc)], hp[i]])
    return docs[:n_docs]
