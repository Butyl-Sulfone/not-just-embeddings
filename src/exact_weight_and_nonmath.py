#!/usr/bin/env python3
"""
Orientation Sign-Flip Geometric Closure (Part A) &
            Non-Math Open-Domain QA + Agglutinative Korean/Turkish Generation (Part B)
======================================================================================
Evaluates exact-weight 2x2 masking, Layer-0 propagation, and agglutinative Q&A probes:

  [Part A] Mechanistic Closure of the Orientation Sign Flip (~5 min):
           Using the controlled numeric and lexical token sets and initializers:
             - Llama-3.1-8B:  numeric_1100 vs. lexical_1100 (GSM8K n=40 native trajectories)
             - OLMo-2-7B:     numeric_1100 vs. lexical_1100 (GSM8K n=40 native trajectories)
             - Qwen2.5-7B:    hanzi_4000 (MGSM-zh n=40 native trajectories)
           Measures the full causal chain from E_in -> LN0 + W_L0 -> Layerwise Hidden States -> Next-Token Logits:
             1. Static constituent & residual geometry: mean_cos, eRank(E_ex), eRank(M_fvt),
                eRank(r_hat), mean_offdiag_cos(r_hat), exact FVT collision rate (anagram collapse),
                and residual energy in U_L0,16, U_emb,64, U_const (constituent char span), U_tgt,16.
             2. Exact Layer-0 transfer function: ||W_L0(LN0(M) - LN0(E))|| / ||W_L0 LN0(E)||
                and cos(W_L0 LN0(M), W_L0 LN0(E)) for Natural vs. Shared-Haar Rot (3s) vs. Isotropic (3s),
                at BOTH natural cosine AND matched cos=0.70.
             3. Real teacher-forced multi-layer hidden-state cosine & relative L2 drift (L0, L1, L4, L_mid, L_last)
                plus immediate next-token KL(P_exact || P_pert) and argmax match % at exact target-token positions!

  [Part B1] Non-Math Open-Domain Multi-Hop QA: HotpotQA (n=150, ~5-6 min):
            Staged gold-supporting-paragraph HotpotQA (150 items; 104 pure non-yes/no non-digit entities,
            97 containing >=5-letter words) on Llama-3.1-8B & Phi-4-14B:
              - Controlled Exact-Weight 2x2 (banning >=5-letter pure ASCII word atoms; retaining ALL 1-4 char
                subwords & single letters with 100% exact weights): Native / Input-Only / Output-Only / Both.
              - Real Cross-Tokenizer Donor Mask on Llama-3.1-8B (banning multi-char English alphabetic tokens
                in V_Llama3.1 \\ V_Mistral32k under exact retained weights): Input-Only / Output-Only / Both.
              - Forced Split-Entity Probe on HotpotQA >=5-letter atomic answer words (Cond Top-1, P(alpha),
                Unbiased Greedy, Eq.(1) +15 Uniform Alpha Bias Recovery).
            Reports normalized SQuAD/HotpotQA EM, Token-F1, Char-F1, Mid-Word Broken Rate, and exact McNemar
            across Full n=150, Pure Non-Numeric Entity n=104, and >=5-Letter Entity n=97!

  [Part B2] Agglutinative Morphologically Rich Languages: Korean (Hangul) & Turkish (~6-7 min):
            Models: Llama-3.1-8B-Instruct & Qwen2.5-7B-Instruct:
              - B2a: Zero-cherry-picking harvested forced-prefix exact-weight continuation collapse
                     (n=100 Korean multi-syllable Hangul atoms + n=100 Turkish diacritic-verified atoms):
                     Native Top-1, Split P(script_char|h), Cond Top-1, Unbiased Greedy, Eq.(1) +15 Recovery.
              - B2b: Free-Form Autoregressive Generation Exact-Weight 2x2 (Native / Input-Only / Output-Only / Both):
                     (i) Contextual Word Copy (n=100 Korean, n=100 Turkish),
                     (ii) Open-Domain Everyday Factual & Agglutinative-Inflection Sentence Generation
                          (n=60 natural Korean Q&A requiring polite -입니다/-습니다 endings;
                           n=60 natural Turkish Q&A requiring agglutinative suffixes/inflections).

Usage:
  Local CPU self-test:
    python3 exact_weight_and_nonmath.py --smoke-test
  Cloud GPU full run:
    PYTHONUNBUFFERED=1 python3 exact_weight_and_nonmath.py --parts A,B1,B2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.eval_harness import LOCAL_BENCH_DIR
from core.experiment_utils import OUT_DIR
from core.model_registry import LOCAL_FILES_ONLY

OUT_JSON = OUT_DIR / "exact_weight_and_nonmath_results.json"

HOTPOT_CANDIDATES = [
    LOCAL_BENCH_DIR / "hotpotqa_150.json",
    ROOT.parent / "data" / "hotpotqa_150.json",
]

MGSM_ZH_PROMPT_FMT = (
    "问题：{q}\n"
    "请逐步推理，并在最后一行严格按照格式 '#### <数字>' 给出最终答案。\n"
    "解答："
)

TR_ONLY_CHARS = set("ğıİşĞŞ")
TR_ALPHA_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZçğıöşüÇĞİÖŞÜ")


def clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_results(path: Path = OUT_JSON) -> Dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_results(data: Dict, path: Path = OUT_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _is_hangul(ch: str) -> bool:
    return 0xAC00 <= ord(ch) <= 0xD7A3


def _is_chinese_hanzi(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF


def _is_turkish_word_char(ch: str) -> bool:
    return ch in TR_ALPHA_CHARS


def _effective_rank_sv(mat: torch.Tensor) -> float:
    s = torch.linalg.svdvals(mat.float().cpu())
    s = s[s > 1e-10]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return round(float(math.exp(float(-(p * p.log()).sum().item()))), 2)


def _paired_mcnemar_exact(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict:
    from scipy.stats import binomtest

    a = np.asarray(hits_a, dtype=np.int64)
    b = np.asarray(hits_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    diff = (a.mean() - b.mean()) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_d = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    lo, hi = np.percentile(boot_d, [2.5, 97.5])
    return {
        "n": n,
        "acc_a_pct": round(float(a.mean() * 100.0), 2),
        "acc_b_pct": round(float(b.mean() * 100.0), 2),
        "diff_pp": round(float(diff), 2),
        "wins": n10,
        "losses": n01,
        "mcnemar_p": p,
        "boot_95ci_pp": [round(float(lo), 2), round(float(hi), 2)],
    }


def _bootstrap_mean_diff(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    diff = float((a - b).mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "n": n,
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff": round(diff, 4),
        "boot_95ci": [round(float(lo), 4), round(float(hi), 4)],
    }


# =============================================================================
# SQUAD / HOTPOTQA NORMALIZATION & METRICS (PURE CPU, TESTED IN --smoke-test)
# =============================================================================
def normalize_squad_answer(s: str) -> str:
    """Standard SQuAD / HotpotQA answer normalization."""
    s = s.lower()
    # Remove punctuation
    s = "".join(ch for ch in s if ch not in string.punctuation)
    # Remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # Collapse whitespace
    s = " ".join(s.split())
    return s


def extract_hotpot_first_line(raw_gen: str) -> str:
    txt = raw_gen.strip()
    if "\n" in txt:
        txt = txt.split("\n", 1)[0].strip()
    txt = re.sub(r"^(?:answer\s*:\s*)", "", txt, flags=re.IGNORECASE).strip()
    return txt


def compute_squad_em_f1(pred: str, gold: str) -> Tuple[int, float, float, int]:
    """Returns (em_hit, token_f1, char_f1, contains_hit)."""
    np_s = normalize_squad_answer(pred)
    ng_s = normalize_squad_answer(gold)
    em = int(np_s == ng_s and len(ng_s) > 0)
    contains = int(len(ng_s) > 0 and (ng_s in np_s))

    ptoks = np_s.split()
    gtoks = ng_s.split()
    if not ptoks and not gtoks:
        tf1 = 1.0
    elif not ptoks or not gtoks:
        tf1 = 0.0
    else:
        common = Counter(ptoks) & Counter(gtoks)
        nsame = sum(common.values())
        if nsame == 0:
            tf1 = 0.0
        else:
            prec = nsame / len(ptoks)
            rec = nsame / len(gtoks)
            tf1 = 2.0 * prec * rec / (prec + rec)

    pchars = list(np_s.replace(" ", ""))
    gchars = list(ng_s.replace(" ", ""))
    if not pchars and not gchars:
        cf1 = 1.0
    elif not pchars or not gchars:
        cf1 = 0.0
    else:
        common_c = Counter(pchars) & Counter(gchars)
        nsame_c = sum(common_c.values())
        if nsame_c == 0:
            cf1 = 0.0
        else:
            prec_c = nsame_c / len(pchars)
            rec_c = nsame_c / len(gchars)
            cf1 = 2.0 * prec_c * rec_c / (prec_c + rec_c)

    return em, tf1, cf1, contains


def detect_mid_word_truncation_en(pred: str, gold: str, min_word_len: int = 5) -> bool:
    """
    True if pred fails exact match on a >=min_word_len alphabetic word in gold AND
    pred emits a strict >=2-char prefix of that word terminated early by space/punct/end.
    """
    pl = pred.lower()
    g_words = [w.lower() for w in re.findall(r"[A-Za-z]+", gold) if len(w) >= min_word_len]
    if not g_words:
        return False
    p_words = [w.lower() for w in re.findall(r"[A-Za-z]+", pl)]
    for gw in g_words:
        if gw in p_words:
            continue
        for pw in p_words:
            if 2 <= len(pw) < len(gw) and gw.startswith(pw):
                return True
    return False


def build_hotpot_gold_context(item: Dict) -> str:
    sf_titles = set(item["supporting_facts"]["title"])
    titles = item["context"]["title"]
    sents = item["context"]["sentences"]
    paras = []
    for t, ss in zip(titles, sents):
        if t in sf_titles:
            paras.append(f"{t}: " + "".join(ss).strip())
    if not paras:
        for t, ss in zip(titles[:2], sents[:2]):
            paras.append(f"{t}: " + "".join(ss).strip())
    return "\n".join(paras)


def split_surface_greedy_retained(
    surf: str,
    surf_to_retained_id: Dict[str, int],
    fallback_encode_char: Callable[[str], List[int]],
    max_piece_len: int = 4,
) -> List[int]:
    """
    Deterministically split `surf` into retained token IDs using greedy longest-match
    over `surf_to_retained_id`, falling back to per-character encoding when needed.
    """
    out: List[int] = []
    i = 0
    n = len(surf)
    while i < n:
        matched = False
        hi = min(n, i + max_piece_len)
        for j in range(hi, i, -1):
            sub = surf[i:j]
            if sub in surf_to_retained_id:
                out.append(surf_to_retained_id[sub])
                i = j
                matched = True
                break
        if not matched:
            out.extend(fallback_encode_char(surf[i]))
            i += 1
    return out


# =============================================================================
# NATURAL KOREAN & TURKISH FREE-FORM AGGLUTINATIVE Q&A PROMPTS (60 EACH)
# Clean, unambiguous everyday knowledge & agglutinative grammar items (zero leakage).
# =============================================================================
KOREAN_FREE_QA_60: List[Dict[str, str]] = [
    {"q": "대한민국의 수도는 어디입니까?", "ans": "서울"},
    {"q": "일본의 수도는 어디입니까?", "ans": "도쿄"},
    {"q": "프랑스의 수도는 어디입니까?", "ans": "파리"},
    {"q": "영국의 수도는 어디입니까?", "ans": "런던"},
    {"q": "독일의 수도는 어디입니까?", "ans": "베를린"},
    {"q": "이탈리아의 수도는 어디입니까?", "ans": "로마"},
    {"q": "중국의 수도는 어디입니까?", "ans": "베이징"},
    {"q": "스페인의 수도는 어디입니까?", "ans": "마드리드"},
    {"q": "캐나다의 수도는 어디입니까?", "ans": "오타와"},
    {"q": "호주의 수도는 어디입니까?", "ans": "캔버라"},
    {"q": "러시아의 수도는 어디입니까?", "ans": "모스크바"},
    {"q": "인도의 수도는 어디입니까?", "ans": "뉴델리"},
    {"q": "브라질의 수도는 어디입니까?", "ans": "브라질리아"},
    {"q": "이집트의 수도는 어디입니까?", "ans": "카이로"},
    {"q": "그리스의 수도는 어디입니까?", "ans": "아테네"},
    {"q": "한국의 공식 언어는 무엇입니까?", "ans": "한국어"},
    {"q": "한국의 고유 문자는 무엇입니까?", "ans": "한글"},
    {"q": "한국의 화폐 단위는 무엇입니까?", "ans": "원"},
    {"q": "한국에서 가장 큰 섬은 어디입니까?", "ans": "제주도"},
    {"q": "한국에서 가장 높은 산은 무엇입니까?", "ans": "한라산"},
    {"q": "서울을 가로질러 흐르는 큰 강은 무엇입니까?", "ans": "한강"},
    {"q": "한글을 창제한 조선의 왕은 누구입니까?", "ans": "세종"},
    {"q": "대한민국의 국기는 무엇입니까?", "ans": "태극기"},
    {"q": "대한민국의 국화는 무엇입니까?", "ans": "무궁화"},
    {"q": "일 년은 모두 몇 계절입니까?", "ans": "사계절|네|4"},
    {"q": "봄 다음으로 오는 계절은 무엇입니까?", "ans": "여름"},
    {"q": "여름 다음으로 오는 계절은 무엇입니까?", "ans": "가을"},
    {"q": "가을 다음으로 오는 계절은 무엇입니까?", "ans": "겨울"},
    {"q": "겨울 다음으로 오는 계절은 무엇입니까?", "ans": "봄"},
    {"q": "태양이 뜨는 방향은 어디입니까?", "ans": "동쪽"},
    {"q": "태양이 지는 방향은 어디입니까?", "ans": "서쪽"},
    {"q": "지구에서 가장 가까운 항성은 무엇입니까?", "ans": "태양"},
    {"q": "지구의 유일한 자연 위성은 무엇입니까?", "ans": "달"},
    {"q": "물이 얼면 무엇이 됩니까?", "ans": "얼음"},
    {"q": "물이 끓으면 무엇으로 변합니까?", "ans": "수증기|증기"},
    {"q": "사람이 숨 쉴 때 꼭 필요한 기체는 무엇입니까?", "ans": "산소"},
    {"q": "식물이 광합성을 할 때 흡수하는 기체는 무엇입니까?", "ans": "이산화탄소"},
    {"q": "세계에서 가장 높은 산은 무엇입니까?", "ans": "에베레스트"},
    {"q": "세계에서 가장 넓은 바다는 무엇입니까?", "ans": "태평양"},
    {"q": "세계에서 가장 긴 강 중 하나로 이집트를 흐르는 강은 무엇입니까?", "ans": "나일"},
    {"q": "피아노 건반의 두 가지 색깔은 무엇입니까?", "ans": "흰색|검은색|하얀"},
    {"q": "바나나의 익은 껍질 색깔은 무엇입니까?", "ans": "노란|노랑"},
    {"q": "맑은 낮 하늘의 색깔은 무엇입니까?", "ans": "파란|파랑|푸른"},
    {"q": "신호등에서 멈춤을 뜻하는 색깔은 무엇입니까?", "ans": "빨간|빨강|적색"},
    {"q": "신호등에서 진행을 뜻하는 색깔은 무엇입니까?", "ans": "초록|녹색|파란"},
    {"q": "꿀을 만드는 곤충은 무엇입니까?", "ans": "꿀벌|벌"},
    {"q": "대나무를 주로 먹는 흑백 곰은 무엇입니까?", "ans": "판다"},
    {"q": "목이 가장 긴 아프리카 초식 동물은 무엇입니까?", "ans": "기린"},
    {"q": "육상에서 가장 빨리 달리는 동물은 무엇입니까?", "ans": "치타"},
    {"q": "바다에서 사는 가장 큰 포유류는 무엇입니까?", "ans": "고래"},
    {"q": "병원에서 환자를 진료하는 직업은 무엇입니까?", "ans": "의사"},
    {"q": "학교에서 학생을 가르치는 직업은 무엇입니까?", "ans": "선생님|교사"},
    {"q": "불이 났을 때 불을 끄는 직업은 무엇입니까?", "ans": "소방관"},
    {"q": "비행기를 조종하는 직업은 무엇입니까?", "ans": "조종사|파일럿"},
    {"q": "식당에서 음식을 만드는 직업은 무엇입니까?", "ans": "요리사|셰프"},
    {"q": "책을 빌려 볼 수 있는 공공 장소는 어디입니까?", "ans": "도서관"},
    {"q": "편지를 부치는 공공 기관은 어디입니까?", "ans": "우체국"},
    {"q": "기차를 타기 위해 가는 장소는 어디입니까?", "ans": "기차역|역"},
    {"q": "비행기를 타기 위해 가는 장소는 어디입니까?", "ans": "공항"},
    {"q": "아플 때 약을 사는 곳은 어디입니까?", "ans": "약국"},
]

# 60 natural Turkish agglutinative morphology & everyday factual Q&A items
# Specifically crafted so correct answers require standard Turkish agglutinative forms & words with ğ/ı/ş/ö/ü/ç!
TURKISH_FREE_QA_60: List[Dict[str, str]] = [
    {"q": "Türkiye'nin başkenti hangi şehirdir?", "ans": "ankara"},
    {"q": "Türkiye'nin en kalabalık şehri hangisidir?", "ans": "istanbul"},
    {"q": "Türkiye'nin resmi dili nedir?", "ans": "türkçe"},
    {"q": "Türkiye'nin para birimi nedir?", "ans": "lira|türk lirası"},
    {"q": "Fransa'nın başkenti hangi şehirdir?", "ans": "paris"},
    {"q": "Almanya'nın başkenti hangi şehirdir?", "ans": "berlin"},
    {"q": "Japonya'nın başkenti hangi şehirdir?", "ans": "tokyo"},
    {"q": "İtalya'nın başkenti hangi şehirdir?", "ans": "roma"},
    {"q": "İngiltere'nin başkenti hangi şehirdir?", "ans": "londra"},
    {"q": "İspanya'nın başkenti hangi şehirdir?", "ans": "madrid"},
    {"q": "Mısır'ın başkenti hangi şehirdir?", "ans": "kahire"},
    {"q": "Yunanistan'ın başkenti hangi şehirdir?", "ans": "atina"},
    {"q": "Rusya'nın başkenti hangi şehirdir?", "ans": "moskova"},
    {"q": "Çin'in başkenti hangi şehirdir?", "ans": "pekin"},
    {"q": "Güney Kore'nin başkenti hangi şehirdir?", "ans": "seul"},
    {"q": "Güneş hangi yönden doğar?", "ans": "doğu"},
    {"q": "Güneş hangi yönden batar?", "ans": "batı"},
    {"q": "Kış mevsiminden sonra hangi mevsim gelir?", "ans": "ilkbahar|bahar"},
    {"q": "İlkbahar mevsiminden sonra hangi mevsim gelir?", "ans": "yaz"},
    {"q": "Yaz mevsiminden sonra hangi mevsim gelir?", "ans": "sonbahar|güz"},
    {"q": "Sonbahar mevsiminden sonra hangi mevsim gelir?", "ans": "kış"},
    {"q": "Su donduğunda neye dönüşür?", "ans": "buz"},
    {"q": "Su kaynadığında neye dönüşür?", "ans": "buhar"},
    {"q": "İnsanların nefes almak için ihtiyaç duyduğu gaz nedir?", "ans": "oksijen"},
    {"q": "Bal üreten böceğin adı nedir?", "ans": "arı"},
    {"q": "Dünyanın en yüksek dağı hangisidir?", "ans": "everest"},
    {"q": "Türkiye'nin en yüksek dağı hangisidir?", "ans": "ağrı"},
    {"q": "Türkiye'nin en büyük gölü hangisidir?", "ans": "van"},
    {"q": "Dünyanın en büyük okyanusu hangisidir?", "ans": "pasifik|büyük okyanus"},
    {"q": "Hastanede hastaları tedavi eden meslek nedir?", "ans": "doktor|hekim"},
    {"q": "Okulda öğrencilere ders anlatan meslek nedir?", "ans": "öğretmen"},
    {"q": "Yangın söndüren meslek nedir?", "ans": "itfaiyeci"},
    {"q": "Uçak kullanan meslek nedir?", "ans": "pilot"},
    {"q": "Kitap ödünç alınan yerin adı nedir?", "ans": "kütüphane"},
    {"q": "İlaç satın alınan yerin adı nedir?", "ans": "eczane"},
    {"q": "Uçakların inip kalktığı yerin adı nedir?", "ans": "havalimanı|havaalanı"},
    {"q": "Gökkuşağındaki sıcak renklerden biri ve dur işareti rengi nedir?", "ans": "kırmızı"},
    {"q": "Olgunlaşmış muzun kabuğu hangi renktedir?", "ans": "sarı"},
    {"q": "Açık bir günde gökyüzü hangi renktedir?", "ans": "mavi"},
    {"q": "Çimenlerin rengi nedir?", "ans": "yeşil"},
    # 20 Turkish agglutinative morphological inflection questions (exact vowel harmony + suffix chains!)
    {"q": "'kitap' kelimesinin çoğul hali nedir?", "ans": "kitaplar"},
    {"q": "'ev' kelimesinin çoğul hali nedir?", "ans": "evler"},
    {"q": "'okul' kelimesinin bulunma hali (-da/-de) nedir?", "ans": "okulda"},
    {"q": "'ev' kelimesinin ayrılma hali (-dan/-den) nedir?", "ans": "evden"},
    {"q": "'masa' kelimesinin çoğul ve bulunma hali (masalar + da) nedir?", "ans": "masalarda"},
    {"q": "'araba' kelimesinin çoğul hali nedir?", "ans": "arabalar"},
    {"q": "'öğrenci' kelimesinin çoğul hali nedir?", "ans": "öğrenciler"},
    {"q": "'şehir' kelimesinin çoğul hali nedir?", "ans": "şehirler"},
    {"q": "'ağaç' kelimesinin çoğul hali nedir?", "ans": "ağaçlar"},
    {"q": "'çocuk' kelimesinin çoğul hali nedir?", "ans": "çocuklar"},
    {"q": "'kapı' kelimesinin çoğul hali nedir?", "ans": "kapılar"},
    {"q": "'pencere' kelimesinin çoğul hali nedir?", "ans": "pencereler"},
    {"q": "'bahçe' kelimesinin bulunma hali nedir?", "ans": "bahçede"},
    {"q": "'sokak' kelimesinin bulunma hali nedir?", "ans": "sokakta"},
    {"q": "'deniz' kelimesinin ayrılma hali nedir?", "ans": "denizden"},
    {"q": "'orman' kelimesinin bulunma hali nedir?", "ans": "ormanda"},
    {"q": "'kitap' kelimesinin birinci tekil iyelik hali (benim ...) nedir?", "ans": "kitabım"},
    {"q": "'ev' kelimesinin birinci çoğul iyelik hali (bizim ...) nedir?", "ans": "evimiz"},
    {"q": "'çalışmak' fiilinin şimdiki zaman üçüncü tekil hali (o ...) nedir?", "ans": "çalışıyor"},
    {"q": "'yazmak' fiilinin şimdiki zaman birinci tekil hali (ben ...) nedir?", "ans": "yazıyorum"},
]


def _check_alt_answer(pred: str, ans_spec: str) -> bool:
    pl = pred.lower().strip()
    for alt in ans_spec.split("|"):
        if alt.lower().strip() in pl:
            return True
    return False


def _korean_polite_ending_intact(txt: str) -> bool:
    """True iff generated Korean sentence contains a complete polite declarative agglutinative ending."""
    return bool(re.search(r"(?:입니다|습니다|합니다|됩니다|있습니다|없습니다|봅니다|옵니다|갑니다|납니다)", txt))


def _korean_broken_hangul_suffix(txt: str) -> bool:
    """True iff output shows mid-suffix truncation (ends in lone '입'/'습'/'합' before punct/space/end)."""
    return bool(re.search(r"(?:입|습|합)(?:[\s.,!?]|$)", txt.strip()))


def _turkish_midword_truncation(pred: str, ans_spec: str) -> bool:
    pl = pred.lower()
    p_words = re.findall(r"[a-zçğıöşü]+", pl)
    for alt in ans_spec.split("|"):
        a = alt.lower().strip()
        if len(a) < 4:
            continue
        if a in pl:
            return False
        for pw in p_words:
            if 2 <= len(pw) < len(a) and a.startswith(pw):
                return True
    return False


def run_cpu_smoke_tests() -> None:
    print("=== RUNNING LOCAL CPU SMOKE TESTS ===", flush=True)
    # 1. SQuAD / HotpotQA EM & F1
    em, tf1, cf1, cont = compute_squad_em_f1("The Greenwich Village, New York City.", "Greenwich Village, New York City")
    assert em == 1 and abs(tf1 - 1.0) < 1e-6 and cont == 1, (em, tf1, cf1, cont)
    em2, tf12, cf12, cont2 = compute_squad_em_f1("Greenw Vill", "Greenwich Village")
    assert em2 == 0 and tf12 == 0.0 and cf12 > 0.5 and detect_mid_word_truncation_en("Greenw Vill", "Greenwich Village")
    print("  [PASS 1/4] HotpotQA SQuAD EM/F1/Char-F1 & mid-word truncation detector exact", flush=True)

    # 2. Greedy retained splitter
    vocab_map = {"Gr": 1, "een": 2, "wich": 3, " ": 4, "V": 5, "ill": 6, "age": 7}
    ids = split_surface_greedy_retained("Greenwich Village", vocab_map, lambda c: [ord(c)], max_piece_len=4)
    assert ids == [1, 2, 3, 4, 5, 6, 7], ids
    print("  [PASS 2/4] Greedy retained subword splitter exact", flush=True)

    # 3. Korean & Turkish Q&A dataset checks
    assert len(KOREAN_FREE_QA_60) == 60 and len(TURKISH_FREE_QA_60) == 60
    assert _korean_polite_ending_intact("대한민국의 수도는 서울입니다.")
    assert not _korean_polite_ending_intact("대한민국의 수도는 서울입.")
    assert _korean_broken_hangul_suffix("대한민국의 수도는 서울입.")
    assert _turkish_midword_truncation("kitap", "kitaplar")
    assert not _turkish_midword_truncation("kitaplar", "kitaplar")
    print("  [PASS 3/4] 60 Korean + 60 Turkish agglutinative Q&A items & detectors exact", flush=True)

    # 4. HotpotQA local file check if present
    hp_path = next((p for p in HOTPOT_CANDIDATES if p.exists()), None)
    if hp_path is not None:
        hp = json.loads(hp_path.read_text(encoding="utf-8"))
        assert len(hp) == 150
        ctx0 = build_hotpot_gold_context(hp[0])
        assert len(ctx0) > 100
        print(f"  [PASS 4/4] HotpotQA staged JSON verified ({len(hp)} items, ctx0={len(ctx0)} chars)", flush=True)
    else:
        print("  [PASS 4/4] HotpotQA path check skipped (not local)", flush=True)
    print("=== ALL CPU SMOKE TESTS PASSED! ===", flush=True)


# =============================================================================
# SHARED GPU HELPERS
# =============================================================================
def _compute_weights_only_W_L0(mod) -> Tuple[torch.Tensor, torch.nn.Module]:
    """Returns stacked Layer-0 projection W_L0 [D_out, d] on CPU float32 and input_layernorm."""
    layer0 = mod.model.layers[0]
    mats = []
    for name in ("q_proj", "k_proj", "v_proj"):
        if hasattr(layer0.self_attn, name):
            mats.append(getattr(layer0.self_attn, name).weight.detach().float().cpu())
    if not mats and hasattr(layer0.self_attn, "qkv_proj"):
        mats.append(layer0.self_attn.qkv_proj.weight.detach().float().cpu())
    for name in ("gate_proj", "up_proj"):
        if hasattr(layer0.mlp, name):
            mats.append(getattr(layer0.mlp, name).weight.detach().float().cpu())
    if len(mats) <= 3 and hasattr(layer0.mlp, "gate_up_proj"):
        mats.append(layer0.mlp.gate_up_proj.weight.detach().float().cpu())
    W_stack = torch.cat(mats, dim=0)
    ln0 = getattr(layer0, "input_layernorm", None)
    if ln0 is None:
        ln0 = torch.nn.Identity()
    return W_stack, ln0


def _top_k_right_sv(mat: torch.Tensor, k: int) -> torch.Tensor:
    """Fast exact top-k right singular vectors [d, k] on CPU float32 using GPU Gram eigh when available."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = mat.detach().to(device=dev, dtype=torch.float32)
    N, d = m.shape
    kk = min(k, N, d)
    if N >= d:
        G = m.T @ m
        _, evecs = torch.linalg.eigh(G)
        U = evecs[:, -kk:].flip(dims=[1]).contiguous().cpu()
        del G, evecs, m
        return U
    _, _, Vh = torch.linalg.svd(m, full_matrices=False)
    U = Vh[:kk].T.contiguous().cpu()
    del Vh, m
    return U


def _orthonormal_basis_from_rows(mat: torch.Tensor, max_k: Optional[int] = None) -> Tuple[torch.Tensor, int]:
    """Orthonormal basis [d, r] of row-span of `mat` [N, d] via SVD (singular values > 1e-5 * s_max)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = mat.detach().to(device=dev, dtype=torch.float32)
    if m.shape[0] == 0:
        return torch.zeros((m.shape[1], 0), dtype=torch.float32), 0
    _, S, Vh = torch.linalg.svd(m, full_matrices=False)
    thresh = max(1e-7, float(S[0].item()) * 1e-5) if S.numel() > 0 else 1e-7
    r = int((S > thresh).sum().item())
    if max_k is not None:
        r = min(r, max_k)
    return Vh[:r].T.contiguous().cpu(), r


def _build_shared_haar_and_iso(
    M_nat: torch.Tensor,
    E_ex: torch.Tensor,
    seed: int = 2027,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact cosine & norm preserving Shared-Haar rotated residual + Isotropic residual."""
    dev = E_ex.device
    dt = E_ex.dtype
    Ef = E_ex.float()
    Mf = M_nat.float()
    norms = Ef.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Eu = Ef / norms
    Mu = F.normalize(Mf, dim=-1)
    cos_t = (Mu * Eu).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
    sin_t = (1.0 - cos_t.pow(2)).clamp_min(0.0).sqrt()
    r_nat = F.normalize(Mu - cos_t * Eu, dim=-1)

    D = Ef.shape[1]
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((D, D), generator=g, dtype=torch.float32).to(dev)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    r_rot = r_nat @ Q.T
    r_rot = F.normalize(r_rot - (r_rot * Eu).sum(dim=-1, keepdim=True) * Eu, dim=-1)
    M_rot = ((cos_t * Eu + sin_t * r_rot) * norms).to(dt)

    gi = torch.Generator(device="cpu").manual_seed(seed + 10000)
    z = torch.randn(Ef.shape, generator=gi, dtype=torch.float32).to(dev)
    r_iso = F.normalize(z - (z * Eu).sum(dim=-1, keepdim=True) * Eu, dim=-1)
    M_iso = ((cos_t * Eu + sin_t * r_iso) * norms).to(dt)
    return M_rot, M_iso


def _build_cos_matched_triple(
    M_nat: torch.Tensor,
    E_ex: torch.Tensor,
    target_cos: float = 0.70,
    seed: int = 2027,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (M_nat_c70, M_rot_c70, M_iso_c70) at EXACT target_cos and exact native L2 norm."""
    dev = E_ex.device
    dt = E_ex.dtype
    Ef = E_ex.float()
    Mf = M_nat.float()
    norms = Ef.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Eu = Ef / norms
    Mu = F.normalize(Mf, dim=-1)
    cos_nat = (Mu * Eu).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
    r_nat = F.normalize(Mu - cos_nat * Eu, dim=-1)
    sin_t = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    M_nat_c = ((target_cos * Eu + sin_t * r_nat) * norms).to(dt)
    M_rot_c, M_iso_c = _build_shared_haar_and_iso(M_nat_c, E_ex, seed=seed)
    return M_nat_c, M_rot_c, M_iso_c


# =============================================================================
# PART A (~5 min): ORIENTATION SIGN-FLIP GEOMETRIC & LAYERWISE TRANSFER CLOSURE
# =============================================================================
@torch.no_grad()
def run_part_a(device: torch.device, dtype: torch.dtype, results: Dict) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import datasets as hf_datasets

    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.experiment_utils import load_full_gsm8k_1319
    from core.experiment_utils import GSM_PROMPT_FMT
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import is_pure_english_lexical_word

    print("\n=== [PART A] ORIENTATION SIGN-FLIP GEOMETRIC & LAYERWISE TRANSFER CLOSURE ===", flush=True)
    t0_a = time.time()
    part_a_out = results.get("part_a_orientation_closure", {})
    gsm_40 = [GSM_PROMPT_FMT.format(q=it["question"]) for it in load_full_gsm8k_1319()[:40]]

    def _gen_native_trajs(mod, enc_prompts: List[List[int]], pad_id: int, eos_set: Set[int], max_new: int = 256, bs: int = 40) -> List[List[int]]:
        out_seqs: List[List[int]] = []
        for s0 in range(0, len(enc_prompts), bs):
            ch = enc_prompts[s0 : s0 + bs]
            B = len(ch)
            ml = max(len(x) for x in ch)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((B, ml), dtype=torch.long, device=device)
            for bi, x in enumerate(ch):
                inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, ml - len(x) :] = 1
            op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
            past = op.past_key_values
            nxt = op.logits[:, -1, :].argmax(dim=-1)
            del op
            gs: List[List[int]] = [[] for _ in range(B)]
            done = [False] * B
            for stp in range(max_new):
                stoks = nxt.tolist()
                all_d = True
                for bi in range(B):
                    if not done[bi]:
                        t = stoks[bi]
                        gs[bi].append(t)
                        if t in eos_set:
                            done[bi] = True
                        else:
                            all_d = False
                if all_d or stp == max_new - 1:
                    break
                msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                past = op.past_key_values
                nxt = op.logits[:, -1, :].argmax(dim=-1)
                del op
            out_seqs.extend(gs)
        return out_seqs

    def _audit_domain_closure(
        mod,
        E_base: torch.Tensor,
        W_L0: torch.Tensor,
        ln0: torch.nn.Module,
        U_l0_16: torch.Tensor,
        U_emb_64: torch.Tensor,
        tids: List[int],
        const_ids_unique: List[int],
        M_fvt: torch.Tensor,
        enc_prompts: List[List[int]],
        nat_gens: List[List[int]],
        eos_set: Set[int],
        label: str,
    ) -> Dict:
        E_ex = E_base[tids].clone()
        t_set = set(tids)
        N = len(tids)
        D = E_base.shape[1]

        # 1. Static intrinsic geometry & constituent subspace U_const
        Ef = E_ex.float().cpu()
        Mf = M_fvt.float().cpu()
        Eu = F.normalize(Ef, dim=-1)
        Mu = F.normalize(Mf, dim=-1)
        cos_nat = (Mu * Eu).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
        r_nat = F.normalize(Mu - cos_nat * Eu, dim=-1)

        # Pairwise cosine collapse & exact FVT collision rate
        G_r = r_nat @ r_nat.T
        off = ~torch.eye(N, dtype=torch.bool)
        mean_off_r = float(G_r[off].mean().item())
        mean_abs_off_r = float(G_r[off].abs().mean().item())
        G_fvt = Mu @ Mu.T
        coll_rate = float((G_fvt[off] > 0.9995).float().mean().item())
        # Count fraction of tokens sharing an identical/near-identical FVT-Mean with >=1 other token
        has_dup = ((G_fvt > 0.9995).sum(dim=-1) > 1).float().mean().item()

        U_const, rank_const = _orthonormal_basis_from_rows(E_base[const_ids_unique])
        U_tgt_16, _ = _orthonormal_basis_from_rows(Ef - Ef.mean(dim=0, keepdim=True), max_k=16)

        def _subspace_stats(M_mat: torch.Tensor) -> Dict:
            Mm = M_mat.float().cpu()
            Mmu = F.normalize(Mm, dim=-1)
            ct = (Mmu * Eu).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
            ru = F.normalize(Mmu - ct * Eu, dim=-1)
            e_l0 = float(((ru @ U_l0_16).pow(2).sum() / ru.pow(2).sum()).item())
            e_em = float(((ru @ U_emb_64).pow(2).sum() / ru.pow(2).sum()).item())
            e_co = float(((ru @ U_const).pow(2).sum() / ru.pow(2).sum()).item()) if U_const.shape[1] > 0 else 0.0
            e_tg = float(((ru @ U_tgt_16).pow(2).sum() / ru.pow(2).sum()).item())
            cos_to_fvt = float((Mmu * Mu).sum(dim=-1).mean().item())

            # Exact Layer-0 weights-only transfer: LN0 -> W_L0
            ex_ln = ln0(E_ex.to(device=device, dtype=dtype)).float().cpu()
            mm_ln = ln0(M_mat.to(device=device, dtype=dtype)).float().cpu()
            # Project in chunks to keep RAM tiny
            y_ex = ex_ln @ W_L0.T
            y_mm = mm_ln @ W_L0.T
            rel_err = float(((y_mm - y_ex).norm(dim=-1) / y_ex.norm(dim=-1).clamp_min(1e-8)).mean().item())
            cos_l0 = float(F.cosine_similarity(y_mm, y_ex, dim=-1).mean().item())
            # Also compute raw residual amplification ||W_L0 r_hat|| / rms_gain
            wr_norm = float((ru @ W_L0.T).norm(dim=-1).mean().item())
            return {
                "mean_cos": round(float(ct.mean().item()), 4),
                "cos_to_fvt": round(cos_to_fvt, 4),
                "erank_r": _effective_rank_sv(ru),
                "E_U_L0_16": round(e_l0, 5),
                "E_U_emb_64": round(e_em, 5),
                "E_U_const": round(e_co, 5),
                "E_U_tgt_16": round(e_tg, 5),
                "W_L0_r_gain": round(wr_norm, 4),
                "L0_proj_rel_err": round(rel_err, 5),
                "L0_proj_cos": round(cos_l0, 5),
            }

        # Build natural & matched-cos=0.70 matrices (3 seeds for rot & iso)
        M_fvt_rot_s = [_build_shared_haar_and_iso(M_fvt, E_ex, seed=sd)[0] for sd in (2027, 2028, 2029)]
        M_fvt_iso_s = [_build_shared_haar_and_iso(M_fvt, E_ex, seed=sd)[1] for sd in (2027, 2028, 2029)]
        M_c70_nat, _, _ = _build_cos_matched_triple(M_fvt, E_ex, target_cos=0.70, seed=2027)
        M_c70_rot_s = [_build_cos_matched_triple(M_fvt, E_ex, target_cos=0.70, seed=sd)[1] for sd in (2027, 2028, 2029)]
        M_c70_iso_s = [_build_cos_matched_triple(M_fvt, E_ex, target_cos=0.70, seed=sd)[2] for sd in (2027, 2028, 2029)]

        static_geom = {
            "n_tokens": N,
            "n_constituents": len(const_ids_unique),
            "rank_U_const": rank_const,
            "eRank_E_ex": _effective_rank_sv(Ef),
            "eRank_M_fvt": _effective_rank_sv(Mf),
            "eRank_r_nat": _effective_rank_sv(r_nat),
            "mean_offdiag_cos_r_nat": round(mean_off_r, 5),
            "mean_abs_offdiag_cos_r_nat": round(mean_abs_off_r, 5),
            "fvt_exact_collision_pair_rate": round(coll_rate, 6),
            "fvt_has_duplicate_tok_pct": round(100.0 * has_dup, 2),
            "fvt_nat": _subspace_stats(M_fvt),
            "fvt_rot_s0": _subspace_stats(M_fvt_rot_s[0]),
            "fvt_iso_s0": _subspace_stats(M_fvt_iso_s[0]),
            "c70_nat": _subspace_stats(M_c70_nat),
            "c70_rot_s0": _subspace_stats(M_c70_rot_s[0]),
            "c70_iso_s0": _subspace_stats(M_c70_iso_s[0]),
        }

        # 2. Teacher-forced layerwise hidden drift & next-token KL on real trajectories
        n_layers = len(mod.model.layers)
        probe_layers = sorted(set([1, 2, 5, n_layers // 2, n_layers]))  # hidden_states[1] = after Layer 0!
        layer_names = {1: "L0", 2: "L1", 5: "L4", n_layers // 2: f"L{n_layers//2 - 1}", n_layers: f"L{n_layers - 1}"}

        # Precompute full sequences & exact reference states per trajectory (keeping only items with >=1 target token!)
        valid_items = []
        for pi, (prm, gen) in enumerate(zip(enc_prompts, nat_gens)):
            g_clean = []
            for t in gen:
                g_clean.append(t)
                if t in eos_set:
                    break
            p_len = len(prm)
            full_ids = prm + g_clean
            tgt_positions = [p_len + j for j, t in enumerate(g_clean) if t in t_set and (p_len + j) < len(full_ids) - 1]
            if not tgt_positions:
                continue
            first_tgt = tgt_positions[0]
            post_positions = list(range(first_tgt, len(full_ids) - 1))
            valid_items.append((pi, full_ids, p_len, tgt_positions, post_positions))

        # Cache Exact reference logits & hidden states at target positions and post positions (CPU float32)
        ref_cache = []
        for pi, full_ids, p_len, tgt_pos, post_pos in valid_items:
            inp_t = torch.tensor([full_ids], dtype=torch.long, device=device)
            op = mod(inputs_embeds=E_base[inp_t], output_hidden_states=True, use_cache=False)
            lg_t = op.logits[0, tgt_pos, :].float()
            lp_t = F.log_softmax(lg_t, dim=-1).cpu()
            pr_t = lp_t.exp()
            am_t = lg_t.argmax(dim=-1).cpu()

            lg_p = op.logits[0, post_pos, :].float()
            lp_p = F.log_softmax(lg_p, dim=-1).cpu()
            pr_p = lp_p.exp()
            am_p = lg_p.argmax(dim=-1).cpu()

            hs_t = {ly: op.hidden_states[ly][0, tgt_pos, :].float().cpu() for ly in probe_layers}
            ref_cache.append((full_ids, p_len, tgt_pos, post_pos, lp_t, pr_t, am_t, lp_p, pr_p, am_p, hs_t))
            del op

        def _eval_tf_matrix(M_mat: torch.Tensor) -> Dict:
            E_fb = E_base.clone()
            E_fb[tids] = M_mat.to(device=device, dtype=dtype)
            kl_tgt_all, kl_post_all = [], []
            am_tgt_all, am_post_all = [], []
            l_cos = {ly: [] for ly in probe_layers}
            l_rel = {ly: [] for ly in probe_layers}

            for full_ids, p_len, tgt_pos, post_pos, lp_t, pr_t, am_t, lp_p, pr_p, am_p, hs_t in ref_cache:
                # Prompt uses exact E_base; generated portion uses E_fb (identical to live fixed-ID feedback!)
                prm_t = torch.tensor(full_ids[:p_len], dtype=torch.long, device=device)
                gen_t = torch.tensor(full_ids[p_len:], dtype=torch.long, device=device)
                embs = torch.cat([E_base[prm_t], E_fb[gen_t]], dim=0).unsqueeze(0)
                op = mod(inputs_embeds=embs, output_hidden_states=True, use_cache=False)

                lg_t = op.logits[0, tgt_pos, :].float().cpu()
                lq_t = F.log_softmax(lg_t, dim=-1)
                kl_t = (pr_t * (lp_t - lq_t)).sum(dim=-1)
                kl_tgt_all.extend(kl_t.tolist())
                am_tgt_all.extend((lg_t.argmax(dim=-1) == am_t).float().tolist())

                lg_p = op.logits[0, post_pos, :].float().cpu()
                lq_p = F.log_softmax(lg_p, dim=-1)
                kl_p = (pr_p * (lp_p - lq_p)).sum(dim=-1)
                kl_post_all.extend(kl_p.tolist())
                am_post_all.extend((lg_p.argmax(dim=-1) == am_p).float().tolist())

                for ly in probe_layers:
                    h_cur = op.hidden_states[ly][0, tgt_pos, :].float().cpu()
                    h_ref = hs_t[ly]
                    l_cos[ly].extend(F.cosine_similarity(h_cur, h_ref, dim=-1).tolist())
                    l_rel[ly].extend(((h_cur - h_ref).norm(dim=-1) / h_ref.norm(dim=-1).clamp_min(1e-8)).tolist())
                del op

            return {
                "n_trajs": len(ref_cache),
                "n_tgt_positions": len(kl_tgt_all),
                "n_post_positions": len(kl_post_all),
                "kl_at_tgt_mean": round(float(np.mean(kl_tgt_all)), 5) if kl_tgt_all else 0.0,
                "kl_at_tgt_median": round(float(np.median(kl_tgt_all)), 5) if kl_tgt_all else 0.0,
                "argmax_match_tgt_pct": round(100.0 * float(np.mean(am_tgt_all)), 2) if am_tgt_all else 0.0,
                "kl_post_mean": round(float(np.mean(kl_post_all)), 5) if kl_post_all else 0.0,
                "argmax_match_post_pct": round(100.0 * float(np.mean(am_post_all)), 2) if am_post_all else 0.0,
                "layer_cos_at_tgt": {layer_names[ly]: round(float(np.mean(l_cos[ly])), 5) for ly in probe_layers},
                "layer_rel_l2_at_tgt": {layer_names[ly]: round(float(np.mean(l_rel[ly])), 5) for ly in probe_layers},
                "_kl_tgt_vec": kl_tgt_all,
            }

        def _agg_3seeds(mats: List[torch.Tensor]) -> Dict:
            runs = [_eval_tf_matrix(m) for m in mats]
            out = {
                "n_trajs": runs[0]["n_trajs"],
                "n_tgt_positions": runs[0]["n_tgt_positions"],
                "kl_at_tgt_mean": round(float(np.mean([r["kl_at_tgt_mean"] for r in runs])), 5),
                "kl_at_tgt_per_seed": [r["kl_at_tgt_mean"] for r in runs],
                "argmax_match_tgt_pct": round(float(np.mean([r["argmax_match_tgt_pct"] for r in runs])), 2),
                "kl_post_mean": round(float(np.mean([r["kl_post_mean"] for r in runs])), 5),
                "argmax_match_post_pct": round(float(np.mean([r["argmax_match_post_pct"] for r in runs])), 2),
                "layer_cos_at_tgt": {
                    k: round(float(np.mean([r["layer_cos_at_tgt"][k] for r in runs])), 5)
                    for k in runs[0]["layer_cos_at_tgt"]
                },
                "layer_rel_l2_at_tgt": {
                    k: round(float(np.mean([r["layer_rel_l2_at_tgt"][k] for r in runs])), 5)
                    for k in runs[0]["layer_rel_l2_at_tgt"]
                },
                "_kl_tgt_s0": runs[0]["_kl_tgt_vec"],
            }
            return out

        tf_fvt_nat = _eval_tf_matrix(M_fvt)
        tf_fvt_rot = _agg_3seeds(M_fvt_rot_s)
        tf_fvt_iso = _agg_3seeds(M_fvt_iso_s)

        tf_c70_nat = _eval_tf_matrix(M_c70_nat)
        tf_c70_rot = _agg_3seeds(M_c70_rot_s)
        tf_c70_iso = _agg_3seeds(M_c70_iso_s)

        boot_fvt = _bootstrap_mean_diff(tf_fvt_nat["_kl_tgt_vec"], tf_fvt_rot["_kl_tgt_s0"]) if tf_fvt_nat["_kl_tgt_vec"] else {}
        boot_c70 = _bootstrap_mean_diff(tf_c70_nat["_kl_tgt_vec"], tf_c70_rot["_kl_tgt_s0"]) if tf_c70_nat["_kl_tgt_vec"] else {}

        print(
            f"  [Part A | {label:24s}] eRk(r)={static_geom['eRank_r_nat']:5.1f} dup={static_geom['fvt_has_duplicate_tok_pct']:5.1f}% "
            f"E_L0={static_geom['c70_nat']['E_U_L0_16']:.4f}->{static_geom['c70_rot_s0']['E_U_L0_16']:.4f} "
            f"E_const={static_geom['c70_nat']['E_U_const']:.3f}->{static_geom['c70_rot_s0']['E_U_const']:.3f} | "
            f"c70 KL_tgt: Nat={tf_c70_nat['kl_at_tgt_mean']:.4f} Rot={tf_c70_rot['kl_at_tgt_mean']:.4f} "
            f"(L0_rel: Nat={tf_c70_nat['layer_rel_l2_at_tgt']['L0']:.4f} vs Rot={tf_c70_rot['layer_rel_l2_at_tgt']['L0']:.4f})",
            flush=True,
        )
        return {
            "static_geom": static_geom,
            "teacher_forced": {
                "fvt_nat": {k: v for k, v in tf_fvt_nat.items() if not k.startswith("_")},
                "fvt_rot_3s": {k: v for k, v in tf_fvt_rot.items() if not k.startswith("_")},
                "fvt_iso_3s": {k: v for k, v in tf_fvt_iso.items() if not k.startswith("_")},
                "c70_nat": {k: v for k, v in tf_c70_nat.items() if not k.startswith("_")},
                "c70_rot_3s": {k: v for k, v in tf_c70_rot.items() if not k.startswith("_")},
                "c70_iso_3s": {k: v for k, v in tf_c70_iso.items() if not k.startswith("_")},
                "boot_kl_fvt_nat_minus_rot_s0": boot_fvt,
                "boot_kl_c70_nat_minus_rot_s0": boot_c70,
            },
        }

    # --- A1 & A2: Llama-3.1-8B & OLMo-2-7B (numeric_1100 vs lexical_1100 on GSM8K) ---
    for mtag, mname in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct"),
        ("olmo2_7b", "allenai/OLMo-2-1124-7B-Instruct"),
    ]:
        if mtag in part_a_out:
            print(f"  [Part A] Skipping {mtag} (already saved)", flush=True)
            continue
        tm0 = time.time()
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        eos_set = set(_get_all_base_eos_ids(mod, tok, Vb))
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else next(iter(eos_set))
        E_base = mod.get_input_embeddings().weight.detach().clone()
        sd_b = _get_single_digit_map(tok, Vb)

        W_L0, ln0 = _compute_weights_only_W_L0(mod)
        U_l0_16 = _top_k_right_sv(W_L0, 16)

        enc_p40 = [tok.encode(p, add_special_tokens=True) for p in gsm_40]
        nat_gens = _gen_native_trajs(mod, enc_p40, pad_id, eos_set, max_new=256, bs=40)

        # Controlled numeric_1100 and lexical_1100 token sets
        num_ids = [
            tid for tid in range(min(Vb, len(tok)))
            if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        num_set = set(num_ids)

        em_counts = Counter()
        for g in nat_gens:
            for tid in g:
                if tid in eos_set:
                    break
                em_counts[tid] += 1
        lex_ids = []
        for tid, _ in em_counts.most_common():
            if tid in eos_set or tid in num_set:
                continue
            if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                lex_ids.append(tid)
                if len(lex_ids) >= 1100:
                    break
        lex_set = set(lex_ids)
        if len(lex_ids) < 1100:
            for tid in range(min(Vb, len(tok))):
                if len(lex_ids) >= 1100:
                    break
                if tid in eos_set or tid in num_set or tid in lex_set:
                    continue
                if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                    lex_ids.append(tid)
                    lex_set.add(tid)

        char_to_id: Dict[str, int] = {}
        for code in range(32, 127):
            enc_c = tok.encode(chr(code), add_special_tokens=False)
            if enc_c:
                char_to_id[chr(code)] = enc_c[0]

        excl = num_set | lex_set
        non_excl = [tid for tid in range(Vb) if tid not in excl]
        samp_e = np.random.default_rng(42).choice(non_excl, size=min(12000, len(non_excl)), replace=False)
        E_ne = E_base[samp_e].float().cpu()
        E_ne = E_ne - E_ne.mean(dim=0, keepdim=True)
        U_emb_64 = _top_k_right_sv(E_ne, 64)
        del E_ne

        dom_out = {}
        for dname, tids in [("numeric_1100", num_ids), ("lexical_1100", lex_ids)]:
            E_ex_d = E_base[tids].clone()
            M_fvt_d = torch.empty_like(E_ex_d)
            const_used: Set[int] = set()
            for ii, tid in enumerate(tids):
                s = decode_piece_surface_fixed(tok, tid)
                if dname == "numeric_1100":
                    c_ids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
                else:
                    c_ids = [char_to_id[ch] for ch in s if ch in char_to_id]
                const_used.update(c_ids)
                vm = E_base[c_ids].float().mean(dim=0) if c_ids else E_ex_d[ii].float()
                M_fvt_d[ii] = (F.normalize(vm, dim=-1) * E_ex_d[ii].float().norm()).to(dtype)

            dom_out[dname] = _audit_domain_closure(
                mod, E_base, W_L0, ln0, U_l0_16, U_emb_64,
                tids, sorted(const_used), M_fvt_d, enc_p40, nat_gens, eos_set,
                label=f"{mtag}/{dname}",
            )
        part_a_out[mtag] = {"domains": dom_out, "elapsed_sec": round(time.time() - tm0, 1)}
        results["part_a_orientation_closure"] = part_a_out
        _save_results(results)
        del mod, E_base, W_L0, U_l0_16, U_emb_64
        clear_mem()

    # --- A3: Qwen2.5-7B (hanzi_4000 on MGSM-zh n=40) ---
    if "qwen25_7b_hanzi" not in part_a_out:
        tm0 = time.time()
        mgsm_ds = hf_datasets.load_dataset("juletxara/mgsm", "zh", split="test")
        p_zh40 = [MGSM_ZH_PROMPT_FMT.format(q=mgsm_ds[i]["question"]) for i in range(40)]
        mp = resolve_model_id("Qwen/Qwen2.5-7B-Instruct")
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        eos_set = set(_get_all_base_eos_ids(mod, tok, Vb))
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else next(iter(eos_set))
        E_base = mod.get_input_embeddings().weight.detach().clone()

        W_L0, ln0 = _compute_weights_only_W_L0(mod)
        U_l0_16 = _top_k_right_sv(W_L0, 16)

        zh_ids = [
            tid for tid in range(min(Vb, len(tok)))
            if (s := decode_piece_surface_fixed(tok, tid)) and len(s) >= 2 and all(_is_chinese_hanzi(c) for c in s)
        ][:4000]
        zh_set = set(zh_ids)
        non_excl = [tid for tid in range(Vb) if tid not in zh_set]
        samp_e = np.random.default_rng(42).choice(non_excl, size=min(12000, len(non_excl)), replace=False)
        E_ne = E_base[samp_e].float().cpu()
        E_ne = E_ne - E_ne.mean(dim=0, keepdim=True)
        U_emb_64 = _top_k_right_sv(E_ne, 64)
        del E_ne

        E_ex_z = E_base[zh_ids].clone()
        M_fvt_z = torch.empty_like(E_ex_z)
        const_used_z: Set[int] = set()
        for ii, tid in enumerate(zh_ids):
            w = decode_piece_surface_fixed(tok, tid)
            c_ids = []
            for ch in w:
                c_ids.extend(tok.encode(ch, add_special_tokens=False))
            const_used_z.update(c_ids)
            vm = E_base[c_ids].float().mean(dim=0) if c_ids else E_ex_z[ii].float()
            M_fvt_z[ii] = (F.normalize(vm, dim=-1) * E_ex_z[ii].float().norm()).to(dtype)

        enc_zh40 = [tok.encode(p, add_special_tokens=True) for p in p_zh40]
        nat_gens_zh = _gen_native_trajs(mod, enc_zh40, pad_id, eos_set, max_new=256, bs=40)

        dom_zh = _audit_domain_closure(
            mod, E_base, W_L0, ln0, U_l0_16, U_emb_64,
            zh_ids, sorted(const_used_z), M_fvt_z, enc_zh40, nat_gens_zh, eos_set,
            label="qwen25_7b/hanzi_4000",
        )
        part_a_out["qwen25_7b_hanzi"] = {"domains": {"hanzi_4000": dom_zh}, "elapsed_sec": round(time.time() - tm0, 1)}
        results["part_a_orientation_closure"] = part_a_out
        _save_results(results)
        del mod, E_base, W_L0, U_l0_16, U_emb_64
        clear_mem()

    print(f"  [PART A DONE] {time.time() - t0_a:.1f}s", flush=True)


# =============================================================================
# PART B1 (~5-6 min): NON-MATH OPEN-DOMAIN MULTI-HOP QA (HotpotQA n=150)
# =============================================================================
@torch.no_grad()
def run_part_b1(device: torch.device, dtype: torch.dtype, results: Dict) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from core.eval_harness import load_hotpotqa_items
    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids

    print("\n=== [PART B1] NON-MATH OPEN-DOMAIN QA: HOTPOTQA (n=150) EXACT-WEIGHT 2x2 + REAL DONOR MASK ===", flush=True)
    t0_b1 = time.time()
    hp_items = load_hotpotqa_items(150)
    assert len(hp_items) == 150

    prompts = []
    golds = []
    idx_non_yn_non_num = []
    idx_len5_entity = []
    for i, it in enumerate(hp_items):
        ctx = build_hotpot_gold_context(it)
        q = it["question"].strip()
        a = it["answer"].strip()
        prm = (
            f"Context:\n{ctx}\n\n"
            f"Question: {q}\n"
            f"Give only the exact short answer (a name, entity, date, or yes/no) with no explanation.\n"
            f"Answer: "
        )
        prompts.append(prm)
        golds.append(a)
        is_yn = a.lower() in ("yes", "no")
        has_dig = any(ch.isdigit() for ch in a)
        if not is_yn and not has_dig:
            idx_non_yn_non_num.append(i)
            if any(len(w) >= 5 and w.isalpha() for w in re.findall(r"[A-Za-z]+", a)):
                idx_len5_entity.append(i)

    b1_out = results.get("part_b1_hotpotqa_n150", {})

    # Pre-load Mistral-7B-v0.3 token surfaces for the Real Cross-Tokenizer Donor Mask on Llama-3.1
    mistral_path = resolve_model_id("mistralai/Mistral-7B-Instruct-v0.3")
    mistral_tok = AutoTokenizer.from_pretrained(mistral_path, local_files_only=LOCAL_FILES_ONLY)
    mistral_surfs: Set[str] = set()
    for tid in range(len(mistral_tok)):
        s = decode_piece_surface_fixed(mistral_tok, tid)
        if s and "\ufffd" not in s:
            mistral_surfs.add(s)
    del mistral_tok

    for mtag, mpath_raw, bs_u in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct", 50),
        ("phi4_14b", "microsoft/phi-4", 25),
    ]:
        if mtag in b1_out:
            print(f"  [Part B1] Skipping {mtag} (already saved)", flush=True)
            continue
        tm0 = time.time()
        mp = mpath_raw if Path(mpath_raw).exists() else resolve_model_id(mpath_raw)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]

        # Build surface maps & banned sets
        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}
        ban_alpha5: Set[int] = set()
        ban_real_mistral: Set[int] = set()
        single_alpha_ids: List[int] = []
        single_alpha_map: Dict[str, int] = {}

        for tid, s in surf_map.items():
            if not s or "\ufffd" in s or not s.isascii():
                continue
            if len(s) == 1 and s.isalpha():
                single_alpha_ids.append(tid)
                if s not in single_alpha_map:
                    single_alpha_map[s] = tid
            core = s[1:] if s.startswith(" ") else s
            if len(core) >= 5 and core.isalpha():
                ban_alpha5.add(tid)
            if len(core) >= 2 and core.isalpha() and (s not in mistral_surfs):
                ban_real_mistral.add(tid)

        def _build_retained_lookup(ban_set: Set[int]) -> Dict[str, int]:
            ret: Dict[str, int] = {}
            for tid, s in surf_map.items():
                if tid in ban_set or not s or "\ufffd" in s or len(s) > 4:
                    continue
                if s not in ret:
                    ret[s] = tid
            return ret

        def _split_prompt_ids(enc_nat: List[List[int]], ban_set: Set[int]) -> List[List[int]]:
            ret_map = _build_retained_lookup(ban_set)
            def _fb_char(ch: str) -> List[int]:
                if ch in ret_map:
                    return [ret_map[ch]]
                return tok.encode(ch, add_special_tokens=False)
            out_enc = []
            for seq in enc_nat:
                new_seq = []
                for tid in seq:
                    if tid in ban_set:
                        new_seq.extend(split_surface_greedy_retained(surf_map[tid], ret_map, _fb_char, max_piece_len=4))
                    else:
                        new_seq.append(tid)
                out_enc.append(new_seq)
            return out_enc

        def _run_hotpot_gen(enc_in: List[List[int]], ban_t: Optional[torch.Tensor]) -> Dict:
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_in), bs_u):
                ch = enc_in[s0 : s0 + bs_u]
                B = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
                past = op.past_key_values
                lg = op.logits[:, -1, :].float()
                if ban_t is not None:
                    lg[:, ban_t] = -1e9
                nxt = lg.argmax(dim=-1)
                del op
                gs: List[List[int]] = [[] for _ in range(B)]
                done = [False] * B
                for stp in range(32):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(B):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            if t in eos_set or "\n" in surf_map.get(t, ""):
                                done[bi] = True
                            else:
                                all_d = False
                    if all_d or stp == 31:
                        break
                    msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                    past = op.past_key_values
                    lg = op.logits[:, -1, :].float()
                    if ban_t is not None:
                        lg[:, ban_t] = -1e9
                    nxt = lg.argmax(dim=-1)
                    del op
                all_g.extend(gs)

            preds = [extract_hotpot_first_line(tok.decode(g, skip_special_tokens=True)) for g in all_g]
            em_hits, tf1s, cf1s, conts, truncs = [], [], [], [], []
            for pr, gd in zip(preds, golds):
                em, tf1, cf1, cont = compute_squad_em_f1(pr, gd)
                em_hits.append(em)
                tf1s.append(tf1)
                cf1s.append(cf1)
                conts.append(cont)
                truncs.append(int(detect_mid_word_truncation_en(pr, gd, min_word_len=5)))

            def _sub(idxs: List[int]) -> Dict:
                return {
                    "n": len(idxs),
                    "em_pct": round(100.0 * float(np.mean([em_hits[i] for i in idxs])), 2),
                    "contains_pct": round(100.0 * float(np.mean([conts[i] for i in idxs])), 2),
                    "token_f1_pct": round(100.0 * float(np.mean([tf1s[i] for i in idxs])), 2),
                    "char_f1_pct": round(100.0 * float(np.mean([cf1s[i] for i in idxs])), 2),
                    "midword_trunc_pct": round(100.0 * float(np.mean([truncs[i] for i in idxs])), 2),
                }

            return {
                "all_150": _sub(list(range(150))),
                "pure_entity_104": _sub(idx_non_yn_non_num),
                "len5_entity_97": _sub(idx_len5_entity),
                "sample_preds": [{"gold": golds[i], "pred": preds[i]} for i in idx_len5_entity[:8]],
                "_em_hits": em_hits,
                "_conts": conts,
                "_tf1s": tf1s,
                "_preds": preds,
            }

        enc_nat = [tok.encode(p, add_special_tokens=True) for p in prompts]
        enc_spl_a5 = _split_prompt_ids(enc_nat, ban_alpha5)
        ban_a5_t = torch.tensor(sorted(ban_alpha5), dtype=torch.long, device=device)

        r_nat = _run_hotpot_gen(enc_nat, None)
        r_inp = _run_hotpot_gen(enc_spl_a5, None)
        r_out = _run_hotpot_gen(enc_nat, ban_a5_t)
        r_bth = _run_hotpot_gen(enc_spl_a5, ban_a5_t)

        print(
            f"  [B1 HotpotQA {mtag:10s} | alpha>=5 (ban={len(ban_alpha5)})]\n"
            f"    All150 EM/F1:  Nat={r_nat['all_150']['em_pct']:5.1f}/{r_nat['all_150']['token_f1_pct']:5.1f}  "
            f"Inp={r_inp['all_150']['em_pct']:5.1f}/{r_inp['all_150']['token_f1_pct']:5.1f}  "
            f"Out={r_out['all_150']['em_pct']:5.1f}/{r_out['all_150']['token_f1_pct']:5.1f}  "
            f"Both={r_bth['all_150']['em_pct']:5.1f}/{r_bth['all_150']['token_f1_pct']:5.1f}\n"
            f"    Ent97  EM/F1:  Nat={r_nat['len5_entity_97']['em_pct']:5.1f}/{r_nat['len5_entity_97']['token_f1_pct']:5.1f}  "
            f"Inp={r_inp['len5_entity_97']['em_pct']:5.1f}/{r_inp['len5_entity_97']['token_f1_pct']:5.1f}  "
            f"Out={r_out['len5_entity_97']['em_pct']:5.1f}/{r_out['len5_entity_97']['token_f1_pct']:5.1f}  "
            f"(Trunc: Nat={r_nat['len5_entity_97']['midword_trunc_pct']:.1f}% -> Out={r_out['len5_entity_97']['midword_trunc_pct']:.1f}%)",
            flush=True,
        )

        # Forced Split-Entity Probe on HotpotQA >=5-letter atomic answer words!
        ret_map_a5 = _build_retained_lookup(ban_alpha5)
        alpha_cont_t = torch.tensor(sorted(set(single_alpha_ids)), dtype=torch.long, device=device)
        probe_items = []
        for idx_i in idx_len5_entity:
            ans = golds[idx_i]
            # Find first >=5-letter pure alpha word in `ans` that is natively single-token (with or without leading space)
            for m in re.finditer(r"[A-Za-z]{5,}", ans):
                w = m.group(0)
                pre_ans = ans[: m.start()]
                w_with_sp = (" " + w) if (m.start() > 0 and ans[m.start() - 1] == " ") else w
                enc_w = tok.encode(w_with_sp, add_special_tokens=False)
                if len(enc_w) == 1 and enc_w[0] in ban_alpha5 and w[-1] in single_alpha_map:
                    w_prefix_str = w_with_sp[:-1]
                    pre_ids = split_surface_greedy_retained(
                        w_prefix_str, ret_map_a5, lambda c: tok.encode(c, add_special_tokens=False), max_piece_len=4
                    )
                    if tok.decode(pre_ids) == w_prefix_str:
                        base_prompt_ids = tok.encode(prompts[idx_i] + pre_ans.rstrip(" "), add_special_tokens=True) if w_with_sp.startswith(" ") else tok.encode(prompts[idx_i] + pre_ans, add_special_tokens=True)
                        probe_items.append({
                            "idx": idx_i,
                            "word": w,
                            "atom_id": enc_w[0],
                            "base_prompt_ids": base_prompt_ids,
                            "split_seq_ids": base_prompt_ids + pre_ids,
                            "final_id": single_alpha_map[w[-1]],
                        })
                        break

        forced_probe_out = {}
        if probe_items:
            def _last_lg(seqs: List[List[int]]) -> torch.Tensor:
                outs = []
                for s0 in range(0, len(seqs), bs_u):
                    ch = seqs[s0 : s0 + bs_u]
                    ml = max(len(x) for x in ch)
                    inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                    for bi, x in enumerate(ch):
                        inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                        msk[bi, ml - len(x) :] = 1
                    outs.append(mod(input_ids=inp, attention_mask=msk).logits[:, -1, :].float())
                return torch.cat(outs, dim=0)

            lg_nat_p = _last_lg([it["base_prompt_ids"] for it in probe_items])
            lg_spl_p = _last_lg([it["split_seq_ids"] for it in probe_items])
            lg_spl_p[:, ban_a5_t] = -1e9

            atom_t = torch.tensor([it["atom_id"] for it in probe_items], dtype=torch.long, device=device)
            fin_t = torch.tensor([it["final_id"] for it in probe_items], dtype=torch.long, device=device)
            nat_top1 = float((lg_nat_p.argmax(dim=-1) == atom_t).float().mean().item() * 100.0)
            pr_msk = F.softmax(lg_spl_p, dim=-1)
            p_alpha_char = float(pr_msk[:, alpha_cont_t].sum(dim=-1).mean().item() * 100.0)
            unb_hits = (lg_spl_p.argmax(dim=-1) == fin_t).long().cpu().tolist()
            cond_top1_ids = alpha_cont_t[lg_spl_p[:, alpha_cont_t].argmax(dim=-1)]
            cond_hits = (cond_top1_ids == fin_t).long().cpu().tolist()
            lg_b = lg_spl_p.clone()
            lg_b[:, alpha_cont_t] += 15.0
            bia_hits = (lg_b.argmax(dim=-1) == fin_t).long().cpu().tolist()
            forced_probe_out = {
                "n_entities": len(probe_items),
                "native_atom_top1_pct": round(nat_top1, 2),
                "split_p_single_alpha_pct": round(p_alpha_char, 2),
                "split_cond_top1_pct": round(100.0 * float(np.mean(cond_hits)), 2),
                "split_unbiased_greedy_pct": round(100.0 * float(np.mean(unb_hits)), 2),
                "split_bias15_recovery_pct": round(100.0 * float(np.mean(bia_hits)), 2),
                "mcnemar_bias_vs_unbiased": _paired_mcnemar_exact(bia_hits, unb_hits),
            }
            print(
                f"  [B1 Forced Split-Entity {mtag} (n={len(probe_items)})] NatTop1={nat_top1:.1f}% "
                f"P(alpha)={p_alpha_char:.2f}% CondTop1={forced_probe_out['split_cond_top1_pct']:.1f}% "
                f"Unb={forced_probe_out['split_unbiased_greedy_pct']:.1f}% +15Bias={forced_probe_out['split_bias15_recovery_pct']:.1f}%",
                flush=True,
            )

        m_entry = {
            "n_banned_alpha5": len(ban_alpha5),
            "alpha5_2x2": {
                "native": {k: v for k, v in r_nat.items() if not k.startswith("_")},
                "input_only": {k: v for k, v in r_inp.items() if not k.startswith("_")},
                "output_only": {k: v for k, v in r_out.items() if not k.startswith("_")},
                "both_split": {k: v for k, v in r_bth.items() if not k.startswith("_")},
                "mcnemar_all150_em_nat_vs_out": _paired_mcnemar_exact(r_nat["_em_hits"], r_out["_em_hits"]),
                "mcnemar_all150_em_inp_vs_out": _paired_mcnemar_exact(r_inp["_em_hits"], r_out["_em_hits"]),
                "mcnemar_ent97_em_nat_vs_out": _paired_mcnemar_exact(
                    [r_nat["_em_hits"][i] for i in idx_len5_entity],
                    [r_out["_em_hits"][i] for i in idx_len5_entity],
                ),
                "mcnemar_ent97_em_inp_vs_out": _paired_mcnemar_exact(
                    [r_inp["_em_hits"][i] for i in idx_len5_entity],
                    [r_out["_em_hits"][i] for i in idx_len5_entity],
                ),
                "boot_ent97_tf1_inp_minus_out": _bootstrap_mean_diff(
                    [r_inp["_tf1s"][i] * 100.0 for i in idx_len5_entity],
                    [r_out["_tf1s"][i] * 100.0 for i in idx_len5_entity],
                ),
            },
            "forced_split_entity_probe": forced_probe_out,
        }

        # On Llama-3.1-8B, ALSO run Real Cross-Tokenizer Donor Mask (V_Llama \ V_Mistral32k)!
        if mtag == "llama31_8b":
            ban_m_t = torch.tensor(sorted(ban_real_mistral), dtype=torch.long, device=device)
            enc_spl_m = _split_prompt_ids(enc_nat, ban_real_mistral)
            rm_inp = _run_hotpot_gen(enc_spl_m, None)
            rm_out = _run_hotpot_gen(enc_nat, ban_m_t)
            rm_bth = _run_hotpot_gen(enc_spl_m, ban_m_t)
            print(
                f"  [B1 Real Donor Mask Llama->Mistral32k (ban={len(ban_real_mistral)})]\n"
                f"    All150 EM/F1: Nat={r_nat['all_150']['em_pct']:5.1f}/{r_nat['all_150']['token_f1_pct']:5.1f}  "
                f"Inp={rm_inp['all_150']['em_pct']:5.1f}/{rm_inp['all_150']['token_f1_pct']:5.1f}  "
                f"Out={rm_out['all_150']['em_pct']:5.1f}/{rm_out['all_150']['token_f1_pct']:5.1f}  "
                f"Both={rm_bth['all_150']['em_pct']:5.1f}/{rm_bth['all_150']['token_f1_pct']:5.1f}",
                flush=True,
            )
            m_entry["real_donor_mistral32k_mask"] = {
                "n_banned": len(ban_real_mistral),
                "input_only": {k: v for k, v in rm_inp.items() if not k.startswith("_")},
                "output_only": {k: v for k, v in rm_out.items() if not k.startswith("_")},
                "both_split": {k: v for k, v in rm_bth.items() if not k.startswith("_")},
                "mcnemar_all150_em_nat_vs_out": _paired_mcnemar_exact(r_nat["_em_hits"], rm_out["_em_hits"]),
                "mcnemar_all150_em_inp_vs_out": _paired_mcnemar_exact(rm_inp["_em_hits"], rm_out["_em_hits"]),
                "mcnemar_ent104_em_inp_vs_out": _paired_mcnemar_exact(
                    [rm_inp["_em_hits"][i] for i in idx_non_yn_non_num],
                    [rm_out["_em_hits"][i] for i in idx_non_yn_non_num],
                ),
            }

        m_entry["elapsed_sec"] = round(time.time() - tm0, 1)
        b1_out[mtag] = m_entry
        results["part_b1_hotpotqa_n150"] = b1_out
        _save_results(results)
        del mod
        clear_mem()

    print(f"  [PART B1 DONE] {time.time() - t0_b1:.1f}s", flush=True)


# =============================================================================
# PART B2 (~6-7 min): AGGLUTINATIVE KOREAN & TURKISH (FORCED + FREE-FORM 2x2)
# =============================================================================
@torch.no_grad()
def run_part_b2(device: torch.device, dtype: torch.dtype, results: Dict) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from core.model_registry import resolve_model_id
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.tokenizer_utils import _get_all_base_eos_ids

    print("\n=== [PART B2] AGGLUTINATIVE KOREAN (HANGUL) & TURKISH: FORCED PREFIX + FREE-FORM 2x2 ===", flush=True)
    t0_b2 = time.time()
    b2_out = results.get("part_b2_agglutinative_kr_tr", {})

    for mtag, mname in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct"),
        ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct"),
    ]:
        if mtag in b2_out:
            print(f"  [Part B2] Skipping {mtag} (already saved)", flush=True)
            continue
        tm0 = time.time()
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_output_embeddings().weight.shape[0]
        Vlim = min(Vb, len(tok))
        eos_l = _get_all_base_eos_ids(mod, tok, Vb)
        eos_set = set(eos_l)
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else eos_l[0]
        surf_map = {tid: decode_piece_surface_fixed(tok, tid) for tid in range(Vlim)}

        # --- Helper: batched last-step logits & batched greedy generation ---
        def _last_lg(seqs: List[List[int]], bs_u: int = 50) -> torch.Tensor:
            outs = []
            for s0 in range(0, len(seqs), bs_u):
                ch = seqs[s0 : s0 + bs_u]
                ml = max(len(x) for x in ch)
                inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(ch), ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                outs.append(mod(input_ids=inp, attention_mask=msk).logits[:, -1, :].float())
            return torch.cat(outs, dim=0)

        def _gen_greedy(enc_in: List[List[int]], ban_t: Optional[torch.Tensor], max_new: int = 48, bs_u: int = 50, stop_nl: bool = True) -> List[str]:
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_in), bs_u):
                ch = enc_in[s0 : s0 + bs_u]
                B = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                op = mod(input_ids=inp, attention_mask=msk, use_cache=True)
                past = op.past_key_values
                lg = op.logits[:, -1, :].float()
                if ban_t is not None:
                    lg[:, ban_t] = -1e9
                nxt = lg.argmax(dim=-1)
                del op
                gs: List[List[int]] = [[] for _ in range(B)]
                done = [False] * B
                for stp in range(max_new):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(B):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            if t in eos_set or (stop_nl and "\n" in surf_map.get(t, "")):
                                done[bi] = True
                            else:
                                all_d = False
                    if all_d or stp == max_new - 1:
                        break
                    msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    op = mod(input_ids=nxt.unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                    past = op.past_key_values
                    lg = op.logits[:, -1, :].float()
                    if ban_t is not None:
                        lg[:, ban_t] = -1e9
                    nxt = lg.argmax(dim=-1)
                    del op
                all_g.extend(gs)
            return [tok.decode(g, skip_special_tokens=True).split("\n")[0].strip() for g in all_g]

        # =====================================================================
        # KOREAN (HANGUL): Harvest 100 atoms + Forced Prefix + Free-Form 2x2
        # =====================================================================
        kr_single_map: Dict[str, int] = {}
        kr_multi_ids: List[int] = []
        kr_cands: List[Tuple[int, str]] = []
        for tid, s in surf_map.items():
            if not s or "\ufffd" in s:
                continue
            if len(s) == 1 and _is_hangul(s):
                if s not in kr_single_map:
                    kr_single_map[s] = tid
            elif len(s) >= 2 and all(_is_hangul(c) for c in s):
                kr_multi_ids.append(tid)
                kr_cands.append((tid, s))
            elif s.startswith(" ") and len(s) >= 3 and all(_is_hangul(c) for c in s[1:]):
                # Also ban space+multi-syllable Hangul tokens!
                kr_multi_ids.append(tid)

        rng_kr = random.Random(2027)
        rng_kr.shuffle(kr_cands)
        kr_atoms = []
        seen_kr: Set[str] = set()
        for tid, w in kr_cands:
            if w in seen_kr or not all(c in kr_single_map for c in w):
                continue
            if tok.encode(w, add_special_tokens=False) != [tid]:
                continue
            pre_ids = [kr_single_map[c] for c in w[:-1]]
            fin_id = kr_single_map[w[-1]]
            if tok.decode(pre_ids) != w[:-1] or tok.decode([fin_id]) != w[-1]:
                continue
            seen_kr.add(w)
            kr_atoms.append({"word": w, "atom_id": tid, "prefix_ids": pre_ids, "final_id": fin_id})
            if len(kr_atoms) >= 100:
                break

        kr_ban_set = set(kr_multi_ids)
        kr_ban_t = torch.tensor(sorted(kr_ban_set), dtype=torch.long, device=device)
        kr_char_t = torch.tensor(sorted(set(kr_single_map.values())), dtype=torch.long, device=device)

        # B2a-KR: Forced Prefix Probe (n=100)
        kr_copy_fmt = "Repeat the exact Korean expression without spaces: {w}\nOutput: "
        kr_nat_seqs = [tok.encode(kr_copy_fmt.format(w=it["word"]), add_special_tokens=True) for it in kr_atoms]
        kr_spl_seqs = [tok.encode(kr_copy_fmt.format(w=it["word"]), add_special_tokens=True) + it["prefix_ids"] for it in kr_atoms]
        lg_kn = _last_lg(kr_nat_seqs)
        lg_ks = _last_lg(kr_spl_seqs)
        lg_ks[:, kr_ban_t] = -1e9
        atom_kt = torch.tensor([it["atom_id"] for it in kr_atoms], dtype=torch.long, device=device)
        fin_kt = torch.tensor([it["final_id"] for it in kr_atoms], dtype=torch.long, device=device)
        kn_top1 = float((lg_kn.argmax(dim=-1) == atom_kt).float().mean().item() * 100.0)
        p_kr = float(F.softmax(lg_ks, dim=-1)[:, kr_char_t].sum(dim=-1).mean().item() * 100.0)
        kr_unb_h = (lg_ks.argmax(dim=-1) == fin_kt).long().cpu().tolist()
        kr_cond_h = (kr_char_t[lg_ks[:, kr_char_t].argmax(dim=-1)] == fin_kt).long().cpu().tolist()
        lg_kb = lg_ks.clone()
        lg_kb[:, kr_char_t] += 15.0
        kr_bia_h = (lg_kb.argmax(dim=-1) == fin_kt).long().cpu().tolist()

        kr_forced = {
            "n": len(kr_atoms),
            "n_banned_multi_hangul": len(kr_ban_set),
            "n_retained_single_hangul": len(kr_single_map),
            "native_atom_top1_pct": round(kn_top1, 2),
            "split_p_hangul_pct": round(p_kr, 2),
            "split_cond_top1_pct": round(100.0 * float(np.mean(kr_cond_h)), 2),
            "split_unbiased_greedy_pct": round(100.0 * float(np.mean(kr_unb_h)), 2),
            "split_bias15_recovery_pct": round(100.0 * float(np.mean(kr_bia_h)), 2),
            "mcnemar_bias_vs_unbiased": _paired_mcnemar_exact(kr_bia_h, kr_unb_h),
        }
        print(
            f"  [B2a Korean Forced {mtag:10s} (n={len(kr_atoms)})] NatTop1={kn_top1:.1f}% P(kr)={p_kr:.2f}% "
            f"Cond={kr_forced['split_cond_top1_pct']:.1f}% Unb={kr_forced['split_unbiased_greedy_pct']:.1f}% "
            f"+15Bias={kr_forced['split_bias15_recovery_pct']:.1f}%",
            flush=True,
        )

        # Split helper for Korean prompts (replace every multi-syllable Hangul token with single Hangul syllables)
        def _split_kr_seq(seq: List[int]) -> List[int]:
            out = []
            for tid in seq:
                if tid in kr_ban_set:
                    s = surf_map[tid]
                    for ch in s:
                        if ch in kr_single_map:
                            out.append(kr_single_map[ch])
                        else:
                            out.extend(tok.encode(ch, add_special_tokens=False))
                else:
                    out.append(tid)
            return out

        # B2b-KR-Copy: Free-Form Multi-Token Copy 2x2 (n=100)
        kr_copy_enc_nat = kr_nat_seqs
        kr_copy_enc_spl = [_split_kr_seq(x) for x in kr_copy_enc_nat]
        kr_copy_res = {}
        kr_copy_hits = {}
        for cname, enc_u, ban_u in [
            ("native", kr_copy_enc_nat, None),
            ("input_only", kr_copy_enc_spl, None),
            ("output_only", kr_copy_enc_nat, kr_ban_t),
            ("both_split", kr_copy_enc_spl, kr_ban_t),
        ]:
            gens_c = _gen_greedy(enc_u, ban_u, max_new=16, bs_u=50)
            hits_c = [int(g.strip().startswith(it["word"])) for g, it in zip(gens_c, kr_atoms)]
            trunc_c = [
                int((not g.strip().startswith(it["word"])) and len(g.strip()) >= 1 and it["word"].startswith(g.strip()[: len(it["word"]) - 1]))
                for g, it in zip(gens_c, kr_atoms)
            ]
            kr_copy_hits[cname] = hits_c
            kr_copy_res[cname] = {
                "exact_copy_pct": round(100.0 * float(np.mean(hits_c)), 2),
                "trunc_pct": round(100.0 * float(np.mean(trunc_c)), 2),
            }
        kr_copy_res["mcnemar_inp_vs_out"] = _paired_mcnemar_exact(kr_copy_hits["input_only"], kr_copy_hits["output_only"])

        # B2b-KR-FreeSent: 60 Natural Korean Factual Q&A Sentences Requiring Polite Agglutinative Endings (-입니다/-습니다)
        kr_qa_prompts = [
            f"질문: {it['q']}\n반드시 '~입니다.' 또는 '~습니다.'로 끝나는 한 문장의 한국어로 답하세요.\n답변: "
            for it in KOREAN_FREE_QA_60
        ]
        kr_qa_enc_nat = [tok.encode(p, add_special_tokens=True) for p in kr_qa_prompts]
        kr_qa_enc_spl = [_split_kr_seq(x) for x in kr_qa_enc_nat]
        kr_qa_res = {}
        kr_qa_ans_hits, kr_qa_pol_hits, kr_qa_both_hits = {}, {}, {}
        for cname, enc_u, ban_u in [
            ("native", kr_qa_enc_nat, None),
            ("input_only", kr_qa_enc_spl, None),
            ("output_only", kr_qa_enc_nat, kr_ban_t),
            ("both_split", kr_qa_enc_spl, kr_ban_t),
        ]:
            gens_q = _gen_greedy(enc_u, ban_u, max_new=48, bs_u=60)
            ans_h = [int(_check_alt_answer(g, it["ans"])) for g, it in zip(gens_q, KOREAN_FREE_QA_60)]
            pol_h = [int(_korean_polite_ending_intact(g)) for g in gens_q]
            both_h = [int(a and p) for a, p in zip(ans_h, pol_h)]
            brk_h = [int(_korean_broken_hangul_suffix(g)) for g in gens_q]
            kr_qa_ans_hits[cname] = ans_h
            kr_qa_pol_hits[cname] = pol_h
            kr_qa_both_hits[cname] = both_h
            kr_qa_res[cname] = {
                "answer_present_pct": round(100.0 * float(np.mean(ans_h)), 2),
                "polite_suffix_intact_pct": round(100.0 * float(np.mean(pol_h)), 2),
                "both_ans_and_suffix_pct": round(100.0 * float(np.mean(both_h)), 2),
                "broken_suffix_pct": round(100.0 * float(np.mean(brk_h)), 2),
                "mean_hangul_chars": round(float(np.mean([sum(_is_hangul(c) for c in g) for g in gens_q])), 2),
                "samples": [{"q": KOREAN_FREE_QA_60[i]["q"], "out": gens_q[i]} for i in range(5)],
            }
        kr_qa_res["mcnemar_both_inp_vs_out"] = _paired_mcnemar_exact(kr_qa_both_hits["input_only"], kr_qa_both_hits["output_only"])
        kr_qa_res["mcnemar_ans_inp_vs_out"] = _paired_mcnemar_exact(kr_qa_ans_hits["input_only"], kr_qa_ans_hits["output_only"])
        kr_qa_res["mcnemar_pol_inp_vs_out"] = _paired_mcnemar_exact(kr_qa_pol_hits["input_only"], kr_qa_pol_hits["output_only"])
        print(
            f"  [B2b Korean Free-Form {mtag:10s}] Copy100: Nat={kr_copy_res['native']['exact_copy_pct']:.1f}% Inp={kr_copy_res['input_only']['exact_copy_pct']:.1f}% "
            f"Out={kr_copy_res['output_only']['exact_copy_pct']:.1f}% | QA60 (Ans+Suffix): "
            f"Nat={kr_qa_res['native']['both_ans_and_suffix_pct']:.1f}% Inp={kr_qa_res['input_only']['both_ans_and_suffix_pct']:.1f}% "
            f"Out={kr_qa_res['output_only']['both_ans_and_suffix_pct']:.1f}% (Pol: Nat={kr_qa_res['native']['polite_suffix_intact_pct']:.1f}% -> Out={kr_qa_res['output_only']['polite_suffix_intact_pct']:.1f}%)",
            flush=True,
        )

        # =====================================================================
        # TURKISH: Harvest 100 pure Turkish atoms (ğ/ı/İ/ş) + Forced + Free-Form 2x2
        # =====================================================================
        tr_single_map: Dict[str, int] = {}
        tr_ban_set: Set[int] = set()
        tr_cands: List[Tuple[int, str]] = []
        for tid, s in surf_map.items():
            if not s or "\ufffd" in s:
                continue
            if len(s) == 1 and _is_turkish_word_char(s):
                if s not in tr_single_map:
                    tr_single_map[s] = tid
            core = s[1:] if s.startswith(" ") else s
            if len(core) >= 4 and all(_is_turkish_word_char(c) for c in core):
                tr_ban_set.add(tid)
                if not s.startswith(" ") and any(c in TR_ONLY_CHARS for c in core):
                    tr_cands.append((tid, s))

        tr_ret_map: Dict[str, int] = {}
        for tid, s in surf_map.items():
            if tid in tr_ban_set or not s or "\ufffd" in s or len(s) > 3:
                continue
            if s not in tr_ret_map:
                tr_ret_map[s] = tid

        rng_tr = random.Random(2027)
        rng_tr.shuffle(tr_cands)
        tr_atoms = []
        seen_tr: Set[str] = set()
        for tid, w in tr_cands:
            if w in seen_tr or w[-1] not in tr_single_map:
                continue
            if tok.encode(w, add_special_tokens=False) != [tid]:
                continue
            pre_ids = split_surface_greedy_retained(
                w[:-1], tr_ret_map, lambda c: tok.encode(c, add_special_tokens=False), max_piece_len=3
            )
            fin_id = tr_single_map[w[-1]]
            if not pre_ids or tok.decode(pre_ids) != w[:-1] or tok.decode([fin_id]) != w[-1]:
                continue
            seen_tr.add(w)
            tr_atoms.append({"word": w, "atom_id": tid, "prefix_ids": pre_ids, "final_id": fin_id})
            if len(tr_atoms) >= 100:
                break

        tr_ban_t = torch.tensor(sorted(tr_ban_set), dtype=torch.long, device=device)
        tr_char_t = torch.tensor(sorted(set(tr_single_map.values())), dtype=torch.long, device=device)

        # B2a-TR: Forced Prefix Probe (n=100)
        tr_copy_fmt = "Repeat the exact Turkish word fragment without spaces: {w}\nOutput: "
        tr_nat_seqs = [tok.encode(tr_copy_fmt.format(w=it["word"]), add_special_tokens=True) for it in tr_atoms]
        tr_spl_seqs = [tok.encode(tr_copy_fmt.format(w=it["word"]), add_special_tokens=True) + it["prefix_ids"] for it in tr_atoms]
        lg_tn = _last_lg(tr_nat_seqs)
        lg_ts = _last_lg(tr_spl_seqs)
        lg_ts[:, tr_ban_t] = -1e9
        atom_tt = torch.tensor([it["atom_id"] for it in tr_atoms], dtype=torch.long, device=device)
        fin_tt = torch.tensor([it["final_id"] for it in tr_atoms], dtype=torch.long, device=device)
        tn_top1 = float((lg_tn.argmax(dim=-1) == atom_tt).float().mean().item() * 100.0)
        p_tr = float(F.softmax(lg_ts, dim=-1)[:, tr_char_t].sum(dim=-1).mean().item() * 100.0)
        tr_unb_h = (lg_ts.argmax(dim=-1) == fin_tt).long().cpu().tolist()
        tr_cond_h = (tr_char_t[lg_ts[:, tr_char_t].argmax(dim=-1)] == fin_tt).long().cpu().tolist()
        lg_tb = lg_ts.clone()
        lg_tb[:, tr_char_t] += 15.0
        tr_bia_h = (lg_tb.argmax(dim=-1) == fin_tt).long().cpu().tolist()

        tr_forced = {
            "n": len(tr_atoms),
            "n_banned_alpha4": len(tr_ban_set),
            "native_atom_top1_pct": round(tn_top1, 2),
            "split_p_tr_char_pct": round(p_tr, 2),
            "split_cond_top1_pct": round(100.0 * float(np.mean(tr_cond_h)), 2),
            "split_unbiased_greedy_pct": round(100.0 * float(np.mean(tr_unb_h)), 2),
            "split_bias15_recovery_pct": round(100.0 * float(np.mean(tr_bia_h)), 2),
            "mcnemar_bias_vs_unbiased": _paired_mcnemar_exact(tr_bia_h, tr_unb_h),
        }
        print(
            f"  [B2a Turkish Forced {mtag:10s} (n={len(tr_atoms)})] NatTop1={tn_top1:.1f}% P(tr)={p_tr:.2f}% "
            f"Cond={tr_forced['split_cond_top1_pct']:.1f}% Unb={tr_forced['split_unbiased_greedy_pct']:.1f}% "
            f"+15Bias={tr_forced['split_bias15_recovery_pct']:.1f}%",
            flush=True,
        )

        def _split_tr_seq(seq: List[int]) -> List[int]:
            out = []
            for tid in seq:
                if tid in tr_ban_set:
                    out.extend(
                        split_surface_greedy_retained(
                            surf_map[tid], tr_ret_map, lambda c: tok.encode(c, add_special_tokens=False), max_piece_len=3
                        )
                    )
                else:
                    out.append(tid)
            return out

        # B2b-TR-Copy: Free-Form Multi-Token Copy 2x2 (n=100)
        tr_copy_enc_nat = tr_nat_seqs
        tr_copy_enc_spl = [_split_tr_seq(x) for x in tr_copy_enc_nat]
        tr_copy_res = {}
        tr_copy_hits = {}
        for cname, enc_u, ban_u in [
            ("native", tr_copy_enc_nat, None),
            ("input_only", tr_copy_enc_spl, None),
            ("output_only", tr_copy_enc_nat, tr_ban_t),
            ("both_split", tr_copy_enc_spl, tr_ban_t),
        ]:
            gens_c = _gen_greedy(enc_u, ban_u, max_new=16, bs_u=50)
            hits_c = [int(g.strip().startswith(it["word"])) for g, it in zip(gens_c, tr_atoms)]
            tr_copy_hits[cname] = hits_c
            tr_copy_res[cname] = {"exact_copy_pct": round(100.0 * float(np.mean(hits_c)), 2)}
        tr_copy_res["mcnemar_inp_vs_out"] = _paired_mcnemar_exact(tr_copy_hits["input_only"], tr_copy_hits["output_only"])

        # B2b-TR-FreeSent: 60 Natural Turkish Factual & Agglutinative-Inflection Q&A
        tr_qa_prompts = [
            f"Soru: {it['q']}\nSadece kısa ve doğru Türkçe cevabı yazın.\nCevap: "
            for it in TURKISH_FREE_QA_60
        ]
        tr_qa_enc_nat = [tok.encode(p, add_special_tokens=True) for p in tr_qa_prompts]
        tr_qa_enc_spl = [_split_tr_seq(x) for x in tr_qa_enc_nat]
        tr_qa_res = {}
        tr_qa_hits = {}
        for cname, enc_u, ban_u in [
            ("native", tr_qa_enc_nat, None),
            ("input_only", tr_qa_enc_spl, None),
            ("output_only", tr_qa_enc_nat, tr_ban_t),
            ("both_split", tr_qa_enc_spl, tr_ban_t),
        ]:
            gens_q = _gen_greedy(enc_u, ban_u, max_new=32, bs_u=60)
            ans_h = [int(_check_alt_answer(g, it["ans"])) for g, it in zip(gens_q, TURKISH_FREE_QA_60)]
            trc_h = [int(_turkish_midword_truncation(g, it["ans"])) for g, it in zip(gens_q, TURKISH_FREE_QA_60)]
            tr_qa_hits[cname] = ans_h
            tr_qa_res[cname] = {
                "all60_acc_pct": round(100.0 * float(np.mean(ans_h)), 2),
                "factual40_acc_pct": round(100.0 * float(np.mean(ans_h[:40])), 2),
                "inflection20_acc_pct": round(100.0 * float(np.mean(ans_h[40:])), 2),
                "midword_trunc_pct": round(100.0 * float(np.mean(trc_h)), 2),
                "samples": [{"q": TURKISH_FREE_QA_60[i]["q"], "gold": TURKISH_FREE_QA_60[i]["ans"], "out": gens_q[i]} for i in (0, 2, 40, 44, 58)],
            }
        tr_qa_res["mcnemar_all60_inp_vs_out"] = _paired_mcnemar_exact(tr_qa_hits["input_only"], tr_qa_hits["output_only"])
        tr_qa_res["mcnemar_all60_nat_vs_out"] = _paired_mcnemar_exact(tr_qa_hits["native"], tr_qa_hits["output_only"])
        print(
            f"  [B2b Turkish Free-Form {mtag:10s}] Copy100: Nat={tr_copy_res['native']['exact_copy_pct']:.1f}% Inp={tr_copy_res['input_only']['exact_copy_pct']:.1f}% "
            f"Out={tr_copy_res['output_only']['exact_copy_pct']:.1f}% | QA60: "
            f"Nat={tr_qa_res['native']['all60_acc_pct']:.1f}% (Infl20={tr_qa_res['native']['inflection20_acc_pct']:.1f}%) "
            f"Inp={tr_qa_res['input_only']['all60_acc_pct']:.1f}% Out={tr_qa_res['output_only']['all60_acc_pct']:.1f}% "
            f"(Infl20={tr_qa_res['output_only']['inflection20_acc_pct']:.1f}%, Trunc={tr_qa_res['output_only']['midword_trunc_pct']:.1f}%)",
            flush=True,
        )

        b2_out[mtag] = {
            "korean": {"forced_prefix_100": kr_forced, "free_copy_100": kr_copy_res, "free_qa_60": kr_qa_res},
            "turkish": {"forced_prefix_100": tr_forced, "free_copy_100": tr_copy_res, "free_qa_60": tr_qa_res},
            "elapsed_sec": round(time.time() - tm0, 1),
        }
        results["part_b2_agglutinative_kr_tr"] = b2_out
        _save_results(results)
        del mod
        clear_mem()

    print(f"  [PART B2 DONE] {time.time() - t0_b2:.1f}s", flush=True)


# =============================================================================
# PART C (~5 min): CLASS-SELECTIVE ORTHOGONAL DE-COLLISION (ZERO-TRAINING FIX!)
#   C1: Joint simultaneous numeric_1100 + lexical_1100 on GSM8K (n=250) for Llama-3.1 & OLMo-2
#       Contrasts: Exact Native vs. Uniform Natural vs. Uniform Rotation (3s) vs.
#       Class-Selective Rotation (3 seeds) vs. Deployable Weights-Only Selective Projection (zero oracle)
#   C2: Joint simultaneous numeric_1100 + native multi-char Hanzi on published MGSM-zh (n=250) on Llama-3.1
#   C3: Live strict-donor reverse Qwen2.5-7B -> Llama-3.1Tok (GSM8K & MGSM-zh n=250, zero oracle!)
# =============================================================================
def _project_out_subspace_rows(M: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """Zero-oracle weights-only projection: remove component inside orthonormal U [d, k], preserve L2 norm."""
    mf = M.float()
    norms = mf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u = U.to(device=mf.device, dtype=torch.float32)
    proj = (mf @ u) @ u.T
    out = mf - proj
    out = F.normalize(out, dim=-1) * norms
    return out.to(dtype=M.dtype, device=M.device)


@torch.no_grad()
def run_part_c(device: torch.device, dtype: torch.dtype, results: Dict) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import datasets as hf_datasets

    from core.eval_harness import extract_gsm8k_gold, extract_pred_num, norm_num
    from core.initializers import apply_transplant_to_model
    from core.model_registry import resolve_model_id
    from core.experiment_utils import build_omp_fixed
    from core.tokenizer_utils import decode_piece_surface_fixed
    from core.experiment_utils import load_full_gsm8k_1319
    from core.tokenizer_utils import _build_htok_from_pids
    from core.experiment_utils import GSM_PROMPT_FMT
    from core.tokenizer_utils import _get_all_base_eos_ids
    from core.tokenizer_utils import _get_single_digit_map
    from core.tokenizer_utils import _build_single_digit_map_donor
    from core.experiment_utils import _over_continuation_stats
    from core.tokenizer_utils import is_pure_english_lexical_word
    from core.experiment_utils import _eval_texts_gsm8k
    from core.tokenizer_utils import _get_exact_shared_donor_ids

    print("\n=== [PART C] CLASS-SELECTIVE ORTHOGONAL DE-COLLISION INITIALIZER (MIXED-CLASS ZERO-TRAINING FIX) ===", flush=True)
    t0_c = time.time()
    part_c_out = results.get("part_c_class_selective_decollision", {})

    gsm_all = load_full_gsm8k_1319()[:250]
    p250 = [GSM_PROMPT_FMT.format(q=it["question"]) for it in gsm_all]
    g250 = [norm_num(extract_gsm8k_gold(it["answer"])) for it in gsm_all]

    mgsm_ds = hf_datasets.load_dataset("juletxara/mgsm", "zh", split="test")
    p_zh250 = [MGSM_ZH_PROMPT_FMT.format(q=row["question"]) for row in mgsm_ds]
    g_zh250 = [norm_num(str(row["answer_number"])) for row in mgsm_ds]

    def _eval_fb_custom(mod, tok, E_base: torch.Tensor, E_fb: torch.Tensor, enc_p: List[List[int]], raw_p: List[str], golds: List[str], pad_id: int, eos_set: Set[int], max_new: int = 320, bs: int = 125) -> Dict:
        all_g: List[List[int]] = []
        for s0 in range(0, len(enc_p), bs):
            ch = enc_p[s0 : s0 + bs]
            B = len(ch)
            ml = max(len(x) for x in ch)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((B, ml), dtype=torch.long, device=device)
            for bi, x in enumerate(ch):
                inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                msk[bi, ml - len(x) :] = 1
            op = mod(inputs_embeds=E_base[inp], attention_mask=msk, use_cache=True)
            past = op.past_key_values
            nxt = op.logits[:, -1, :].argmax(dim=-1)
            del op
            gs: List[List[int]] = [[] for _ in range(B)]
            done = [False] * B
            for stp in range(max_new):
                stoks = nxt.tolist()
                all_d = True
                for bi in range(B):
                    if not done[bi]:
                        t = stoks[bi]
                        gs[bi].append(t)
                        if t in eos_set:
                            done[bi] = True
                        else:
                            all_d = False
                if all_d or stp == max_new - 1:
                    break
                msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                op = mod(inputs_embeds=E_fb[nxt].unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                past = op.past_key_values
                nxt = op.logits[:, -1, :].argmax(dim=-1)
                del op
            all_g.extend(gs)
        texts = [tok.decode(g, skip_special_tokens=True) for g in all_g]
        ev = _eval_texts_gsm8k(texts, raw_p, golds, all_g, norm_num, extract_pred_num, _over_continuation_stats)
        return {"acc_pct": ev["acc_pct"], "strict_hash_pct": ev["strict_hash_pct"], "_hits": ev["hits"], "_gens": all_g}

    # --- C1 & C2: Llama-3.1-8B & OLMo-2-7B Joint Simultaneous Numeric + Lexical (and Llama-3.1 Joint Numeric + Hanzi MGSM-zh!) ---
    for mtag, mname in [
        ("llama31_8b", "meta-llama/Llama-3.1-8B-Instruct"),
        ("olmo2_7b", "allenai/OLMo-2-1124-7B-Instruct"),
    ]:
        if mtag in part_c_out:
            print(f"  [Part C] Skipping {mtag} (already saved)", flush=True)
            continue
        tm0 = time.time()
        mp = resolve_model_id(mname)
        tok = AutoTokenizer.from_pretrained(mp, local_files_only=LOCAL_FILES_ONLY)
        mod = AutoModelForCausalLM.from_pretrained(mp, dtype=dtype, local_files_only=LOCAL_FILES_ONLY).to(device).eval()
        Vb = mod.get_input_embeddings().weight.shape[0]
        eos_set = set(_get_all_base_eos_ids(mod, tok, Vb))
        pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else next(iter(eos_set))
        E_base = mod.get_input_embeddings().weight.detach().clone()
        sd_b = _get_single_digit_map(tok, Vb)

        W_L0, _ = _compute_weights_only_W_L0(mod)
        U_l0_16 = _top_k_right_sv(W_L0, 16)
        del W_L0

        enc_gsm = [tok.encode(p, add_special_tokens=True) for p in p250]
        ev_ex = _eval_fb_custom(mod, tok, E_base, E_base, enc_gsm, p250, g250, pad_id, eos_set, max_new=320, bs=125)
        nat_gens = ev_ex["_gens"]

        num_ids = [
            tid for tid in range(min(Vb, len(tok)))
            if (s := decode_piece_surface_fixed(tok, tid)) and s.isascii() and s.isdigit() and 2 <= len(s) <= 3
        ][:1100]
        num_set = set(num_ids)

        em_counts = Counter()
        for g in nat_gens:
            for tid in g:
                if tid in eos_set:
                    break
                em_counts[tid] += 1
        lex_ids = []
        for tid, _ in em_counts.most_common():
            if tid in eos_set or tid in num_set:
                continue
            if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                lex_ids.append(tid)
                if len(lex_ids) >= 1100:
                    break
        lex_set = set(lex_ids)
        if len(lex_ids) < 1100:
            for tid in range(min(Vb, len(tok))):
                if len(lex_ids) >= 1100:
                    break
                if tid in eos_set or tid in num_set or tid in lex_set:
                    continue
                if is_pure_english_lexical_word(decode_piece_surface_fixed(tok, tid), min_letters=3):
                    lex_ids.append(tid)
                    lex_set.add(tid)

        char_to_id: Dict[str, int] = {}
        for code in range(32, 127):
            enc_c = tok.encode(chr(code), add_special_tokens=False)
            if enc_c:
                char_to_id[chr(code)] = enc_c[0]

        excl = num_set | lex_set
        non_excl = [tid for tid in range(Vb) if tid not in excl]
        samp_e = np.random.default_rng(42).choice(non_excl, size=min(12000, len(non_excl)), replace=False)
        E_ne = E_base[samp_e].float().cpu()
        E_ne = E_ne - E_ne.mean(dim=0, keepdim=True)
        U_emb_64 = _top_k_right_sv(E_ne, 64)
        del E_ne

        # Build FVT-Mean and Blend-50 for BOTH numeric_1100 and lexical_1100
        E_ex_n = E_base[num_ids].clone()
        E_ex_l = E_base[lex_ids].clone()
        M_fvt_n = torch.empty_like(E_ex_n)
        for ii, tid in enumerate(num_ids):
            s = decode_piece_surface_fixed(tok, tid)
            c_ids = [sd_b[int(ch)] for ch in s if ch.isdigit()]
            vm = E_base[c_ids].float().mean(dim=0) if c_ids else E_ex_n[ii].float()
            M_fvt_n[ii] = (F.normalize(vm, dim=-1) * E_ex_n[ii].float().norm()).to(dtype)
        M_fvt_l = torch.empty_like(E_ex_l)
        for ii, tid in enumerate(lex_ids):
            s = decode_piece_surface_fixed(tok, tid)
            c_ids = [char_to_id[ch] for ch in s if ch in char_to_id]
            vm = E_base[c_ids].float().mean(dim=0) if c_ids else E_ex_l[ii].float()
            M_fvt_l[ii] = (F.normalize(vm, dim=-1) * E_ex_l[ii].float().norm()).to(dtype)

        M_b50_n = (F.normalize(0.5 * E_ex_n.float() + 0.5 * M_fvt_n.float(), dim=-1) * E_ex_n.float().norm(dim=-1, keepdim=True)).to(dtype)
        M_b50_l = (F.normalize(0.5 * E_ex_l.float() + 0.5 * M_fvt_l.float(), dim=-1) * E_ex_l.float().norm(dim=-1, keepdim=True)).to(dtype)

        U_proj = U_l0_16 if mtag == "llama31_8b" else U_emb_64
        c1_regimes = {}
        for rname, Mn, Ml in [
            ("joint_fvt_mean", M_fvt_n, M_fvt_l),
            ("joint_blend50", M_b50_n, M_b50_l),
            ("joint_hybrid_b50num_fvtlex", M_b50_n, M_fvt_l),
        ]:
            # 1) Uniform Natural
            E_unif_nat = E_base.clone()
            E_unif_nat[num_ids] = Mn
            E_unif_nat[lex_ids] = Ml
            ev_un = _eval_fb_custom(mod, tok, E_base, E_unif_nat, enc_gsm, p250, g250, pad_id, eos_set)

            # 2) Uniform Rotation (3 seeds) & 3) Class-Selective Rotation (3 seeds)
            ur_accs, sr_accs = [], []
            ur_h0, sr_h0 = None, None
            for sd_i in (2027, 2028, 2029):
                Mn_rot, _ = _build_shared_haar_and_iso(Mn, E_ex_n, seed=sd_i)
                Ml_rot, _ = _build_shared_haar_and_iso(Ml, E_ex_l, seed=sd_i)

                E_ur = E_base.clone()
                E_ur[num_ids] = Mn_rot
                E_ur[lex_ids] = Ml_rot
                ev_ur = _eval_fb_custom(mod, tok, E_base, E_ur, enc_gsm, p250, g250, pad_id, eos_set)
                ur_accs.append(ev_ur["acc_pct"])

                E_sr = E_base.clone()
                E_sr[num_ids] = Mn_rot
                E_sr[lex_ids] = Ml
                ev_sr = _eval_fb_custom(mod, tok, E_base, E_sr, enc_gsm, p250, g250, pad_id, eos_set)
                sr_accs.append(ev_sr["acc_pct"])

                if sd_i == 2027:
                    ur_h0, sr_h0 = ev_ur["_hits"], ev_sr["_hits"]

            # 4) Deployable Zero-Oracle Weights-Only Selective Projection (numeric projected out of U_proj; lexical untouched!)
            E_sp = E_base.clone()
            E_sp[num_ids] = _project_out_subspace_rows(Mn, U_proj)
            E_sp[lex_ids] = Ml
            ev_sp = _eval_fb_custom(mod, tok, E_base, E_sp, enc_gsm, p250, g250, pad_id, eos_set)

            print(
                f"  [Part C1 {mtag:10s} | {rname:26s}] Exact={ev_ex['acc_pct']:5.1f}% | "
                f"UnifNat={ev_un['acc_pct']:5.1f}% | UnifRot3={np.mean(ur_accs):5.1f}% | "
                f"SelectRot3={np.mean(sr_accs):5.1f}% | SelectProj(0-oracle)={ev_sp['acc_pct']:5.1f}%",
                flush=True,
            )
            c1_regimes[rname] = {
                "exact_acc_pct": ev_ex["acc_pct"],
                "uniform_natural_acc_pct": ev_un["acc_pct"],
                "uniform_rot_3s": {"mean_pct": round(float(np.mean(ur_accs)), 2), "per_seed": ur_accs},
                "selective_rot_3s": {"mean_pct": round(float(np.mean(sr_accs)), 2), "std_pct": round(float(np.std(sr_accs)), 2), "per_seed": sr_accs},
                "selective_proj_zero_oracle_acc_pct": ev_sp["acc_pct"],
                "mcnemar_s2027_selrot_vs_unifnat": _paired_mcnemar_exact(sr_h0, ev_un["_hits"]),
                "mcnemar_s2027_selrot_vs_unifrot": _paired_mcnemar_exact(sr_h0, ur_h0),
                "mcnemar_selproj_vs_unifnat": _paired_mcnemar_exact(ev_sp["_hits"], ev_un["_hits"]),
            }

        m_rec = {"c1_joint_numeric_lexical_gsm8k": c1_regimes}

        # --- C2: Llama-3.1-8B Joint Simultaneous Numeric + Chinese Hanzi on Published MGSM-zh (n=250) ---
        if mtag == "llama31_8b":
            zh_ids_l3 = [
                tid for tid in range(min(Vb, len(tok)))
                if (s := decode_piece_surface_fixed(tok, tid)) and len(s) >= 2 and all(_is_chinese_hanzi(c) for c in s)
            ]
            E_ex_zh = E_base[zh_ids_l3].clone()
            M_fvt_zh = torch.empty_like(E_ex_zh)
            for ii, tid in enumerate(zh_ids_l3):
                w = decode_piece_surface_fixed(tok, tid)
                c_ids = []
                for ch in w:
                    c_ids.extend(tok.encode(ch, add_special_tokens=False))
                vm = E_base[c_ids].float().mean(dim=0) if c_ids else E_ex_zh[ii].float()
                M_fvt_zh[ii] = (F.normalize(vm, dim=-1) * E_ex_zh[ii].float().norm()).to(dtype)

            enc_zh = [tok.encode(p, add_special_tokens=True) for p in p_zh250]
            ev_zh_ex = _eval_fb_custom(mod, tok, E_base, E_base, enc_zh, p_zh250, g_zh250, pad_id, eos_set)

            E_zh_un = E_base.clone()
            E_zh_un[num_ids] = M_b50_n
            E_zh_un[zh_ids_l3] = M_fvt_zh
            ev_zh_un = _eval_fb_custom(mod, tok, E_base, E_zh_un, enc_zh, p_zh250, g_zh250, pad_id, eos_set)

            ur_zh, sr_zh = [], []
            ur_zh_h0, sr_zh_h0 = None, None
            for sd_i in (2027, 2028, 2029):
                Mn_rot, _ = _build_shared_haar_and_iso(M_b50_n, E_ex_n, seed=sd_i)
                Mz_rot, _ = _build_shared_haar_and_iso(M_fvt_zh, E_ex_zh, seed=sd_i)

                E_z_ur = E_base.clone()
                E_z_ur[num_ids] = Mn_rot
                E_z_ur[zh_ids_l3] = Mz_rot
                r_ur = _eval_fb_custom(mod, tok, E_base, E_z_ur, enc_zh, p_zh250, g_zh250, pad_id, eos_set)
                ur_zh.append(r_ur["acc_pct"])

                E_z_sr = E_base.clone()
                E_z_sr[num_ids] = Mn_rot
                E_z_sr[zh_ids_l3] = M_fvt_zh
                r_sr = _eval_fb_custom(mod, tok, E_base, E_z_sr, enc_zh, p_zh250, g_zh250, pad_id, eos_set)
                sr_zh.append(r_sr["acc_pct"])
                if sd_i == 2027:
                    ur_zh_h0, sr_zh_h0 = r_ur["_hits"], r_sr["_hits"]

            E_z_sp = E_base.clone()
            E_z_sp[num_ids] = _project_out_subspace_rows(M_b50_n, U_l0_16)
            E_z_sp[zh_ids_l3] = M_fvt_zh
            ev_zh_sp = _eval_fb_custom(mod, tok, E_base, E_z_sp, enc_zh, p_zh250, g_zh250, pad_id, eos_set)

            print(
                f"  [Part C2 Llama-3.1 MGSM-zh Joint (1.1k num + {len(zh_ids_l3)} Hanzi)] Exact={ev_zh_ex['acc_pct']:5.1f}% | "
                f"UnifNat={ev_zh_un['acc_pct']:5.1f}% | UnifRot3={np.mean(ur_zh):5.1f}% | "
                f"SelectRot3={np.mean(sr_zh):5.1f}% | SelectProj(0-oracle)={ev_zh_sp['acc_pct']:5.1f}%",
                flush=True,
            )
            m_rec["c2_joint_numeric_hanzi_mgsm_zh"] = {
                "n": 250,
                "n_hanzi_tokens": len(zh_ids_l3),
                "exact_acc_pct": ev_zh_ex["acc_pct"],
                "uniform_natural_acc_pct": ev_zh_un["acc_pct"],
                "uniform_rot_3s": {"mean_pct": round(float(np.mean(ur_zh)), 2), "per_seed": ur_zh},
                "selective_rot_3s": {"mean_pct": round(float(np.mean(sr_zh)), 2), "per_seed": sr_zh},
                "selective_proj_zero_oracle_acc_pct": ev_zh_sp["acc_pct"],
                "mcnemar_s2027_selrot_vs_unifnat": _paired_mcnemar_exact(sr_zh_h0, ev_zh_un["_hits"]),
                "mcnemar_s2027_selrot_vs_unifrot": _paired_mcnemar_exact(sr_zh_h0, ur_zh_h0),
                "mcnemar_selproj_vs_unifnat": _paired_mcnemar_exact(ev_zh_sp["_hits"], ev_zh_un["_hits"]),
            }

        m_rec["elapsed_sec"] = round(time.time() - tm0, 1)
        part_c_out[mtag] = m_rec
        results["part_c_class_selective_decollision"] = part_c_out
        _save_results(results)
        del mod, E_base, U_l0_16, U_emb_64
        clear_mem()

    # --- C3: Live Strict-Donor Reverse Qwen2.5-7B -> Llama-3.1Tok (Zero-Oracle Weights-Only Selective Projection!) ---
    if "c3_live_reverse_strict_donor" not in part_c_out:
        tm0 = time.time()
        b_name, d_name = "Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"
        b_mod, b_tok, d_tok, tm_ridge, extra_d = build_omp_fixed(b_name, d_name, device, dtype)
        b_mod = b_mod.to(device).eval()
        Vb = b_mod.get_input_embeddings().weight.shape[0]
        E_nat_dev = tm_ridge.E_b_in.to(device=device, dtype=dtype)
        W_L0_q, _ = _compute_weights_only_W_L0(b_mod)
        U_l0_16_q = _top_k_right_sv(W_L0_q, 16)
        del W_L0_q
        exact_shared_dids = _get_exact_shared_donor_ids(tm_ridge, b_tok, d_tok, Vb, decode_piece_surface_fixed)

        mod_B, off_B = apply_transplant_to_model(b_mod, tm_ridge, device, protected_base_ids=[])
        del b_mod
        clear_mem()
        ht_B = _build_htok_from_pids(d_tok, b_tok, tm_ridge, extra_d, {}, [], off_B)
        sd_d = _build_single_digit_map_donor(d_tok, tm_ridge.donor_vocab_size)
        sd_set = set(sd_d.values())
        eos_set = set(tm_ridge.eos_stop_ids)
        b_pad = b_tok.pad_token_id if isinstance(b_tok.pad_token_id, int) else (b_tok.eos_token_id if isinstance(b_tok.eos_token_id, int) else 0)

        E_ridge = mod_B.get_input_embeddings().weight.detach().clone()
        E_fvt = E_ridge.clone()
        don_num_ids, don_lex_ids = [], []
        for did in range(tm_ridge.donor_vocab_size):
            if did in eos_set or did in sd_set or did in exact_shared_dids:
                continue
            s = decode_piece_surface_fixed(d_tok, did)
            if s and "\ufffd" not in s:
                bids = b_tok.encode(s, add_special_tokens=False)
                if bids:
                    E_fvt[did] = E_nat_dev[bids].float().mean(dim=0).to(dtype)
                if s.isascii() and s.isdigit() and len(s) >= 2:
                    don_num_ids.append(did)
                else:
                    don_lex_ids.append(did)

        # Build zero-oracle class-selective variants:
        #   - Anchor Ridge + Selective Layer-0 projection on numeric donor-only rows (and vs. uniform projection on all donor-only rows!)
        #   - Piece Mean (FVT) + Selective Layer-0 projection on numeric donor-only rows
        E_ridge_sel = E_ridge.clone()
        E_ridge_sel[don_num_ids] = _project_out_subspace_rows(E_ridge[don_num_ids], U_l0_16_q)
        E_ridge_all = E_ridge.clone()
        E_ridge_all[don_num_ids + don_lex_ids] = _project_out_subspace_rows(E_ridge[don_num_ids + don_lex_ids], U_l0_16_q)

        E_fvt_sel = E_fvt.clone()
        E_fvt_sel[don_num_ids] = _project_out_subspace_rows(E_fvt[don_num_ids], U_l0_16_q)

        def _eval_rev_live(E_fb: torch.Tensor, enc_p: List[List[int]], raw_p: List[str], golds: List[str]) -> Dict:
            all_g: List[List[int]] = []
            for s0 in range(0, len(enc_p), 125):
                ch = enc_p[s0 : s0 + 125]
                B = len(ch)
                ml = max(len(x) for x in ch)
                inp = torch.full((B, ml), b_pad, dtype=torch.long, device=device)
                msk = torch.zeros((B, ml), dtype=torch.long, device=device)
                for bi, x in enumerate(ch):
                    inp[bi, ml - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                    msk[bi, ml - len(x) :] = 1
                op = mod_B(inputs_embeds=E_nat_dev[inp], attention_mask=msk, use_cache=True)
                past = op.past_key_values
                nxt = op.logits[:, -1, :].argmax(dim=-1)
                del op
                gs: List[List[int]] = [[] for _ in range(B)]
                done = [False] * B
                for stp in range(320):
                    stoks = nxt.tolist()
                    all_d = True
                    for bi in range(B):
                        if not done[bi]:
                            t = stoks[bi]
                            gs[bi].append(t)
                            if t in eos_set:
                                done[bi] = True
                            else:
                                all_d = False
                    if all_d or stp == 319:
                        break
                    msk = torch.cat([msk, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
                    op = mod_B(inputs_embeds=E_fb[nxt].unsqueeze(1), attention_mask=msk, past_key_values=past, use_cache=True)
                    past = op.past_key_values
                    nxt = op.logits[:, -1, :].argmax(dim=-1)
                    del op
                all_g.extend(gs)
            texts = [ht_B.decode(g) for g in all_g]
            ev = _eval_texts_gsm8k(texts, raw_p, golds, all_g, norm_num, extract_pred_num, _over_continuation_stats)
            return {"acc_pct": ev["acc_pct"], "strict_hash_pct": ev["strict_hash_pct"], "_hits": ev["hits"]}

        enc_nat_gsm = [b_tok.encode(p, add_special_tokens=True) for p in p250]
        enc_nat_zh = [b_tok.encode(p, add_special_tokens=True) for p in p_zh250]
        c3_res = {"n_don_num": len(don_num_ids), "n_don_lex": len(don_lex_ids)}
        for tname, ep, rp, gd in [("gsm8k_250", enc_nat_gsm, p250, g250), ("mgsm_zh_250", enc_nat_zh, p_zh250, g_zh250)]:
            r_ridge = _eval_rev_live(E_ridge, ep, rp, gd)
            r_nsel = _eval_rev_live(E_ridge_sel, ep, rp, gd)
            r_nall = _eval_rev_live(E_ridge_all, ep, rp, gd)
            r_fvt = _eval_rev_live(E_fvt, ep, rp, gd)
            r_fsel = _eval_rev_live(E_fvt_sel, ep, rp, gd)
            print(
                f"  [Part C3 Live Rev {tname:11s}] Ridge={r_ridge['acc_pct']:5.1f}% -> Ridge+SelProj={r_nsel['acc_pct']:5.1f}% "
                f"(UnifProj={r_nall['acc_pct']:5.1f}%) | FVT={r_fvt['acc_pct']:5.1f}% -> FVT+SelProj={r_fsel['acc_pct']:5.1f}%",
                flush=True,
            )
            c3_res[tname] = {
                "ridge_base": {k: v for k, v in r_ridge.items() if k != "_hits"},
                "ridge_selproj_num": {k: v for k, v in r_nsel.items() if k != "_hits"},
                "ridge_unifproj_all": {k: v for k, v in r_nall.items() if k != "_hits"},
                "fvt_base": {k: v for k, v in r_fvt.items() if k != "_hits"},
                "fvt_selproj_num": {k: v for k, v in r_fsel.items() if k != "_hits"},
                "mcnemar_ridge_sel_vs_base": _paired_mcnemar_exact(r_nsel["_hits"], r_ridge["_hits"]),
                "mcnemar_fvt_sel_vs_base": _paired_mcnemar_exact(r_fsel["_hits"], r_fvt["_hits"]),
            }
        c3_res["elapsed_sec"] = round(time.time() - tm0, 1)
        part_c_out["c3_live_reverse_strict_donor"] = c3_res
        results["part_c_class_selective_decollision"] = part_c_out
        _save_results(results)
        del mod_B, E_nat_dev, E_ridge, E_fvt, E_ridge_sel, E_ridge_all, E_fvt_sel
        clear_mem()

    print(f"  [PART C DONE] {time.time() - t0_c:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orientation Closure + Non-Math Open-Domain QA & Agglutinative Languages + Class-Selective De-Collision")
    parser.add_argument("--smoke-test", action="store_true", help="Run local CPU self-tests only")
    parser.add_argument("--parts", type=str, default="A,B1,B2,C", help="Comma-separated parts from {A, B1, B2, C}")
    args = parser.parse_args()

    if args.smoke_test:
        run_cpu_smoke_tests()
        return

    from core.experiment_utils import get_device

    device = get_device()
    dtype = torch.bfloat16
    parts_req = {p.strip().upper() for p in args.parts.split(",") if p.strip()}
    results = _load_results()
    t0 = time.time()
    print(f"[ExactWeight] Device={device} | Parts={sorted(parts_req)} | Out={OUT_JSON}", flush=True)

    if "A" in parts_req:
        run_part_a(device, dtype, results)
    if "B1" in parts_req:
        run_part_b1(device, dtype, results)
    if "B2" in parts_req:
        run_part_b2(device, dtype, results)
    if "C" in parts_req:
        run_part_c(device, dtype, results)

    results["meta"] = {
        "completed_parts": sorted(parts_req),
        "total_elapsed_sec": round(time.time() - t0, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save_results(results)
    print(f"\n=== [COMPLETE] Total={time.time() - t0:.1f}s | Saved to {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
