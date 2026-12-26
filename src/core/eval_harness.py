#!/usr/bin/env python3
"""
Strict Parity Evaluation Harness:
  - GSM8K & MATH-500 (exact numeric / boxed equivalence, multi-EOS stopping)
  - Executable Python Code (sandboxed subprocess exec with timeout; supports HumanEval & MBPP)
  - ARC-Challenge & MMLU-subset (log-likelihood multiple-choice)
  - Spontaneous Homoglyph / Cross-Script / HTML-Entity / Lexical / CamelCase Detour Classifier
  - Multilingual & Code Compression Fertility Meter (tokens / char)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import re
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

LOCAL_BENCH_DIR = Path(os.environ.get("LOCAL_BENCH_DIR", str(Path(__file__).resolve().parents[2] / "data")))

GSM_PROMPT_FMT = "Question: {q}\nLet's solve this step by step and end with '#### <number>'.\nSolution:"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_full_gsm8k_1319() -> List[Dict]:
    p = LOCAL_BENCH_DIR / "gsm8k_test_1319.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"question": row["question"], "answer": row["answer"]} for row in ds]

WORD_NUM_RE = re.compile(
    r"\b(ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\b",
    flags=re.I,
)
FULLWIDTH_PUNCT_RE = re.compile(r"[\uff01-\uff5e]")  # ： ， （ ） ； ＝ etc.
UNICODE_MATH_OP_RE = re.compile(r"[\u2190-\u21ff\u2200-\u22ff]")  # → ← ≠ ≤ ≥ × ÷ etc.
HTML_ENTITY_RE = re.compile(r"&(?:gt|lt|amp|nbsp|quot|#\d+);")
CAMEL_MUTATION_RE = re.compile(r"\bdef\s+([a-z]+[A-Z][A-Za-z0-9]*)\s*\(")

# Multilingual fertility probe corpus (EN, ZH, JA, KO, AR, HI, Code)
FERTILITY_SAMPLES: Dict[str, str] = {
    "en": "Recent advances in large language models demonstrate that subword tokenization strongly shapes numerical reasoning and syntactic composition across domains.",
    "zh": "大语言模型在跨分词器迁移过程中，输出端的词表锁定现象会导致数学推理与代码生成出现显著退化，而无需微调的外科手术式词表保护能够以极小代价恢复核心能力。",
    "ja": "大規模言語モデルのトークナイザー移植において、出力語彙の非合成性が数値計算やプログラミングの精度を急落させる原因となる。",
    "ko": "대규모 언어 모델의 토크나이저 전이 과정에서 출력 측 비합성성은 수학적 추론과 코드 생성 성능을 심각하게 저하시킬 수 있습니다.",
    "ar": "تُظهر النماذج اللغوية الكبيرة أن تغيير أداة التقطيع يؤدي إلى تراجع حاد في الحساب والبرمجة بسبب قفل التمثيل في طبقة الإخراج.",
    "hi": "बड़े भाषा मॉडल में टोकनाइज़र स्थानांतरण के दौरान आउटपुट स्तर पर टोकन लॉक-इन गणितीय तर्क और कोड निर्माण को गंभीर रूप से प्रभावित करता है।",
    "code": "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    res = [intervals[0]]\n    for start, end in intervals[1:]:\n        if start <= res[-1][1]:\n            res[-1] = (res[-1][0], max(res[-1][1], end))\n        else:\n            res.append((start, end))\n    return res\n",
}


def has_repetition_loop(text: str) -> bool:
    if re.search(r"(.{6,40}?)\1{3,}", text):
        return True
    toks = text.split()
    if len(toks) >= 24 and len(set(toks[-24:])) <= 5:
        return True
    return False


def classify_detours(text: str, expected_fn_name: Optional[str] = None) -> Dict[str, bool]:
    """Detect spontaneous output-side Homoglyph / Cross-Script / HTML / Lexical / CamelCase detours."""
    has_fw = bool(FULLWIDTH_PUNCT_RE.search(text))
    has_uni_op = bool(UNICODE_MATH_OP_RE.search(text))
    has_html = bool(HTML_ENTITY_RE.search(text))
    has_word_num = bool(WORD_NUM_RE.search(text))
    has_loop = has_repetition_loop(text)
    has_camel = False
    if expected_fn_name and "_" in expected_fn_name:
        parts = expected_fn_name.split("_")
        camel = parts[0] + "".join(p.capitalize() for p in parts[1:] if p)
        if camel in text and expected_fn_name not in text:
            has_camel = True
    elif CAMEL_MUTATION_RE.search(text):
        has_camel = True
    return {
        "fullwidth_homoglyph": has_fw,
        "unicode_op_homoglyph": has_uni_op,
        "html_entity_detour": has_html,
        "word_number_detour": has_word_num,
        "camel_case_mutation": has_camel,
        "repetition_loop": has_loop,
        "any_homoglyph_or_html": has_fw or has_uni_op or has_html,
    }


def extract_gsm8k_gold(ans_text: str) -> str:
    m = re.search(r"####\s*(-?[\d,\.]+)", ans_text)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    depth = 0
    start = idx + 7
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return ""


def extract_pred_num(text: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    target = clean if clean else text
    bx = extract_boxed(target)
    if bx:
        m = re.search(r"-?[\d,]+(?:\.\d+)?", bx.replace("$", ""))
        if m:
            return m.group(0).replace(",", "").strip()
    for pat in [
        r"####\s*\$?(-?[\d,]+(?:\.\d+)?)",
        r"(?:Final Answer|final answer|Answer|answer)\s*(?:is|:|=)\s*\$?(-?[\d,]+(?:\.\d+)?)",
    ]:
        ms = re.findall(pat, target)
        if ms:
            return ms[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", target.replace(",", ""))
    return nums[-1].strip() if nums else ""


def norm_num(s: str) -> str:
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return s.strip()


def make_ban_logits_processor(ban_ids: List[int], device: torch.device) -> Optional[LogitsProcessorList]:
    if not ban_ids:
        return None
    ban_t = torch.tensor(sorted(set(ban_ids)), dtype=torch.long, device=device)

    class BanTokens(LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores[:, ban_t] = -1e9
            return scores

    return LogitsProcessorList([BanTokens()])


@torch.no_grad()
def eval_gsm8k_encoded(
    mod,
    enc_prompts: List[List[int]],
    golds: List[str],
    decode_fn: Callable[[List[int]], str],
    device: torch.device,
    eos_ids: List[int],
    pad_id: int,
    max_new_tokens: int = 256,
    bs: int = 16,
    logits_processor: Optional[LogitsProcessorList] = None,
) -> Dict:
    hits, loops, word_fb, homoglyphs, lens, previews = [], [], [], [], [], []
    for s in range(0, len(enc_prompts), bs):
        sub = enc_prompts[s : s + bs]
        max_l = max(len(x) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, x in enumerate(sub):
            inp[bi, max_l - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, max_l - len(x) :] = 1
        gen = mod.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_ids,
            logits_processor=logits_processor,
        )
        for bi in range(len(sub)):
            nid = gen[bi, max_l:]
            em = torch.zeros_like(nid, dtype=torch.bool)
            for eid in eos_ids:
                em |= nid == eid
            ep = em.nonzero(as_tuple=True)[0]
            if len(ep) > 0:
                nid = nid[: ep[0].item()]
            id_list = nid.tolist()
            txt = decode_fn(id_list)
            pred = norm_num(extract_pred_num(txt))
            gold = golds[s + bi]
            ok = 1 if (pred == gold and gold != "") else 0
            det = classify_detours(txt)
            hits.append(ok)
            loops.append(1 if det["repetition_loop"] else 0)
            word_fb.append(1 if (not ok and det["word_number_detour"]) else 0)
            homoglyphs.append(1 if det["any_homoglyph_or_html"] else 0)
            lens.append(len(id_list))
            if len(previews) < 3:
                previews.append({"gold": gold, "pred": pred, "ok": ok, "detours": det, "txt": txt[:240]})
    return {
        "n": len(hits),
        "gsm8k_acc_pct": round(100.0 * float(np.mean(hits)), 2),
        "loop_pct": round(100.0 * float(np.mean(loops)), 2),
        "word_fallback_pct": round(100.0 * float(np.mean(word_fb)), 2),
        "homoglyph_pct": round(100.0 * float(np.mean(homoglyphs)), 2),
        "mean_gen_toks": round(float(np.mean(lens)), 1),
        "previews": previews,
    }


def extract_python_code(text: str, stub: str) -> str:
    """
    Robust extractor supporting BOTH fenced markdown answers and raw HumanEval function-body completions:
      1. Strips <think>...</think> blocks if present.
      2. If a complete ```python ... ``` block exists, extracts it.
      3. Otherwise strips any trailing closing ``` fence.
      4. If the output does not redefine `def `, treats it as a direct HumanEval completion of `stub`,
         truncating cleanly at the first new top-level `def `/`class `/`if __name__`/`assert ` line.
    """
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.S)
    if m:
        code = m.group(1)
    else:
        code = clean.split("```")[0]
    if not re.search(r"^\s*def\s+", code, flags=re.M):
        # Raw HumanEval body continuation: truncate at first unindented non-empty top-level block
        kept_lines = []
        for ln in code.splitlines():
            if kept_lines and ln and not ln[0].isspace() and re.match(r"^(def |class |if __name__|assert |print\(|# Test|# Example)", ln):
                break
            kept_lines.append(ln)
        body = "\n".join(kept_lines)
        # Ensure stub ends with newline before body
        code = stub.rstrip("\n") + "\n" + body.lstrip("\n")
    return code


def _exec_worker(code: str, test_code: str, q: mp.Queue):
    ns: Dict = {}
    try:
        compiled = compile(code + "\n" + test_code, "<eval>", "exec")
    except SyntaxError:
        q.put("SYNTAX")
        return
    except Exception:
        q.put("ERROR")
        return
    try:
        exec(compiled, ns, ns)
        q.put("PASS")
    except IndentationError:
        q.put("INDENT")
    except Exception:
        q.put("FAIL")


def run_python_unit_test(code: str, test_code: str, timeout_sec: float = 3.0) -> str:
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_worker, args=(code, test_code, q))
    p.start()
    p.join(timeout_sec)
    if p.is_alive():
        p.terminate()
        p.join()
        return "TIMEOUT"
    return q.get() if not q.empty() else "ERROR"


@torch.no_grad()
def eval_code_tasks_encoded(
    mod,
    tasks: List[Tuple[str, str]],
    enc_prompts: List[List[int]],
    decode_fn: Callable[[List[int]], str],
    device: torch.device,
    eos_ids: List[int],
    pad_id: int,
    max_new_tokens: int = 220,
    bs: int = 8,
    logits_processor: Optional[LogitsProcessorList] = None,
) -> Dict:
    outcomes = []
    detour_counts = {
        "fullwidth_homoglyph": 0,
        "unicode_op_homoglyph": 0,
        "html_entity_detour": 0,
        "camel_case_mutation": 0,
        "repetition_loop": 0,
    }
    previews = []
    for s in range(0, len(enc_prompts), bs):
        sub = enc_prompts[s : s + bs]
        max_l = max(len(x) for x in sub)
        inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, x in enumerate(sub):
            inp[bi, max_l - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, max_l - len(x) :] = 1
        gen = mod.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_ids,
            logits_processor=logits_processor,
        )
        for bi in range(len(sub)):
            idx = s + bi
            nid = gen[bi, max_l:]
            em = torch.zeros_like(nid, dtype=torch.bool)
            for eid in eos_ids:
                em |= nid == eid
            ep = em.nonzero(as_tuple=True)[0]
            if len(ep) > 0:
                nid = nid[: ep[0].item()]
            raw_txt = decode_fn(nid.tolist())
            stub, test_code = tasks[idx]
            fn_m = re.search(r"def\s+([a-zA-Z0-9_]+)\s*\(", stub)
            fn_name = fn_m.group(1) if fn_m else None
            det = classify_detours(raw_txt, expected_fn_name=fn_name)
            for k in detour_counts:
                if det[k]:
                    detour_counts[k] += 1
            code = extract_python_code(raw_txt, stub)
            status = run_python_unit_test(code, test_code)
            outcomes.append(status)
            if len(previews) < 4:
                previews.append({"idx": idx, "status": status, "detours": det, "raw": raw_txt[:260]})
    n = max(1, len(outcomes))
    return {
        "n": len(outcomes),
        "pass_at_1_pct": round(100.0 * sum(1 for x in outcomes if x == "PASS") / n, 2),
        "syntax_err_pct": round(100.0 * sum(1 for x in outcomes if x in ("SYNTAX", "INDENT")) / n, 2),
        "fail_pct": round(100.0 * sum(1 for x in outcomes if x == "FAIL") / n, 2),
        "detour_pcts": {k: round(100.0 * v / n, 2) for k, v in detour_counts.items()},
        "previews": previews,
    }


@torch.no_grad()
def eval_mcq_loglik(
    mod,
    items: List[Dict],
    encode_fn: Callable[[str], List[int]],
    device: torch.device,
) -> Dict:
    """Multiple-choice evaluation (ARC-Challenge / MMLU) via length-normalized completion log-likelihood."""
    correct = 0
    for it in items:
        q = f"Question: {it['question']}\nAnswer:"
        q_ids = encode_fn(q)
        labels = it["choices"]["label"]
        texts = it["choices"]["text"]
        gold = it["answerKey"]
        best_ll = -1e18
        best_lbl = None
        for lbl, txt in zip(labels, texts):
            full_ids = encode_fn(q + " " + txt)
            if len(full_ids) <= len(q_ids):
                continue
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = mod(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            logp = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
            comp_ll = float(logp[len(q_ids) - 1 :].mean().item())
            if comp_ll > best_ll:
                best_ll = comp_ll
                best_lbl = lbl
        if best_lbl == gold:
            correct += 1
    return {"n": len(items), "acc_pct": round(100.0 * correct / max(1, len(items)), 2)}


def measure_multilingual_fertility(encode_fn: Callable[[str], List[int]]) -> Dict[str, float]:
    """Tokens per character across 7 languages/domains (lower = better compression)."""
    out = {}
    for lang, txt in FERTILITY_SAMPLES.items():
        toks = encode_fn(txt)
        out[lang] = round(len(toks) / max(1, len(txt)), 4)
    out["mean_non_en"] = round(float(np.mean([out[k] for k in ("zh", "ja", "ko", "ar", "hi")])), 4)
    return out


def load_gsm8k_eval(n: int = 200, use_hf: bool = True) -> List[Dict]:
    for cand in (LOCAL_BENCH_DIR / "gsm8k_test_1319.json", LOCAL_BENCH_DIR / "gsm8k_test_200.json"):
        if cand.exists():
            items = json.load(open(cand))
            return items[:n] if n > 0 else items
    if use_hf:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [{"question": x["question"], "answer": x["answer"]} for x in ds]
        return items[:n] if n > 0 else items
    raise FileNotFoundError(f"No GSM8K benchmark found in {LOCAL_BENCH_DIR}")


def load_gsm8k_train_items(n: int = 500) -> List[Dict]:
    cand = LOCAL_BENCH_DIR / "gsm8k_train_500.json"
    if cand.exists():
        items = json.load(open(cand))
        return items[:n] if n > 0 else items
    from datasets import load_dataset
    split = f"train[:{n}]" if n > 0 else "train"
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [{"question": x["question"], "answer": x["answer"]} for x in ds]


def load_arc_eval(n: int = 100, use_hf: bool = True) -> List[Dict]:
    cand = LOCAL_BENCH_DIR / "arc_challenge_200.json"
    if cand.exists():
        items = json.load(open(cand))
        return items[:n] if n > 0 else items
    if use_hf:
        from datasets import load_dataset
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = [{"question": x["question"], "choices": x["choices"], "answerKey": x["answerKey"]} for x in ds]
        return items[:n] if n > 0 else items
    raise FileNotFoundError(f"No ARC benchmark found in {LOCAL_BENCH_DIR}")


def load_hotpotqa_items(n: int = 150) -> List[Dict]:
    cands = [LOCAL_BENCH_DIR / f"hotpotqa_{n}.json", LOCAL_BENCH_DIR / "hotpotqa_500.json", LOCAL_BENCH_DIR / "hotpotqa_150.json"]
    for cand in cands:
        if cand.exists():
            items = json.loads(cand.read_text(encoding="utf-8"))
            if len(items) >= n:
                return items[:n]
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{n}]")
    return list(ds)


def load_mgsm_zh_items(n: int = 250) -> List[Dict]:
    cand = LOCAL_BENCH_DIR / "mgsm_zh_250.json"
    if cand.exists():
        items = json.loads(cand.read_text(encoding="utf-8"))
        return items[:n] if n > 0 else items
    from datasets import load_dataset
    ds = load_dataset("juletxara/mgsm", "zh", split="test")
    items = [{"question": row["question"], "answer_number": row["answer_number"], "answer": str(row["answer_number"])} for row in ds]
    return items[:n] if n > 0 else items


def load_math500_items(n: int = 200) -> List[Dict]:
    cand = LOCAL_BENCH_DIR / "math500_500.json"
    if cand.exists():
        items = json.loads(cand.read_text(encoding="utf-8"))
        return items[:n] if n > 0 else items
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = list(ds)
    return items[:n] if n > 0 else items


def load_humaneval_items(n: int = 164) -> List[Dict]:
    cand = LOCAL_BENCH_DIR / "humaneval_164.json"
    if cand.exists():
        items = json.loads(cand.read_text(encoding="utf-8"))
        return items[:n] if n > 0 else items
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    items = list(ds)
    return items[:n] if n > 0 else items


def load_mbpp_train_items(n: int = 200) -> List[Dict]:
    cand = LOCAL_BENCH_DIR / "mbpp_code_pb_400.json"
    if cand.exists():
        items = json.loads(cand.read_text(encoding="utf-8"))
        return items[:n] if n > 0 else items
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    items = [{"problem": row.get("prompt", ""), "steps": [row.get("code", "")]} for row in ds]
    return items[:n] if n > 0 else items


def load_humaneval_or_local_code(n: int = 164, use_hf: bool = True) -> List[Tuple[str, str]]:
    he_local = LOCAL_BENCH_DIR / "humaneval_164.json"
    if he_local.exists():
        raw = json.load(open(he_local))
        tasks = [(x["prompt"], f"{x['test']}\ncheck({x['entry_point']})\n") for x in raw]
        return tasks[:n] if n > 0 else tasks
    if use_hf:
        try:
            from datasets import load_dataset
            ds = load_dataset("openai/openai_humaneval", split="test")
            tasks = [(x["prompt"], f"{x['test']}\ncheck({x['entry_point']})\n") for x in ds]
            return tasks[:n] if n > 0 else tasks
        except Exception as e:
            print(f"[CodeEval] HF HumanEval load failed ({e}).", flush=True)
    raise RuntimeError("HumanEval dataset (openai/openai_humaneval) could not be loaded from HuggingFace Hub.")


# Convenience re-exports for experiment scripts
from core.tokenizer_utils import _get_all_base_eos_ids  # noqa: E402,F401
