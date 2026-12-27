# Complete Paired Statistical Ledger (Exact McNemar & 10,000-Draw Bootstrap)

All paired binary accuracy contrasts hold batch size, prompt wrapper, token cap, and parser strictly fixed and compute exact two-sided binomial McNemar tests (`W--L` discordant win/loss counts) alongside 10,000-draw problem-clustered bootstrap 95% confidence intervals. Across all 37 primary contrasts in **Appendix Table 5**, every contrast (`p <= 0.0161`) passes Holm–Bonferroni multiple-testing correction (`p_Holm <= 0.019 < 0.05`). The smaller HotpotQA 3k retention slice (`n = 150`, `p = 0.125`, NS) is reported separately in Appendix Table 14B, while scaled HotpotQA (`n = 500`) confirms `+3.0 pp` (`p = 2.75e-4`, 20.0 pp below native). Multi-seed rotation rows report both the primary-seed paired McNemar count and the 3-seed or 5-seed mean delta. Expanded multilingual, code, ZeTT, three-seed, 25M/100M scaling, brief prose, and higher-LR exact tests appear in Appendix Tables 6D, 10C–D, 11, 13A–C, and 14C.

| Contrast | n | W--L | Delta (pp) | 95% CI (pp) | Exact McNemar p | Paper Table & Notes |
|---|---:|---:|---:|---|---:|---|
| Exact 2x2 Llama-3.1-8B: Native vs. Output | 250 | 199--0 | +79.6 | [74.4, 84.4] | 2.49e-60 | Tables 1A, 5, 6A; In--Out +66.4 pp |
| Exact 2x2 OLMo-2-7B: Native vs. Output | 250 | 195--1 | +77.6 | [72.4, 82.8] | 3.92e-57 | Tables 1A, 5, 6A; In--Out +51.6 pp |
| Exact 2x2 Phi-4-mini: Native vs. Output | 250 | 209--0 | +83.6 | [78.8, 88.0] | 2.43e-63 | Table 6A; In--Out +67.2 pp |
| Exact 2x2 Phi-4-14B: Native vs. Output | 250 | 211--0 | +84.4 | [79.6, 88.8] | 6.08e-64 | Tables 1A, 5, 6A; In--Out +82.4 pp |
| Exact 2x2 Llama-3.1 MGSM-zh: Native vs. Output | 250 | 141--1 | +56.0 | [49.6, 62.0] | 5.13e-41 | Tables 1A, 5, 6A; In--Out 132--1 |
| HotpotQA Llama-3.1 (Mistral-32k): Native vs. Output | 150 | 38--4 | +22.7 | [14.7, 30.7] | 5.65e-08 | Tables 1A, 5; Ent-99 35--3 (+32.3 pp) |
| HotpotQA Phi-4-14B (Mistral-32k): Native vs. Output | 150 | 41--3 | +25.3 | [18.0, 32.7] | 1.62e-09 | Tables 5, 14B; Ent-99 38--3 (+35.4 pp) |
| Korean Polite QA (Llama-3.1): Native vs. Output | 60 | 54--0 | +90.0 | [81.7, 96.7] | 1.11e-16 | Table 5, App. C.1; Joint In--Out 47--1 (+76.7 pp) |
| Turkish QA (Llama-3.1): Native vs. Output | 60 | 16--0 | +26.7 | [16.7, 38.3] | 3.05e-05 | Table 5, App. C.1; 40 factual + 20 inflected |
| Terminal `[1,1,1,3]` vs. `[3,1,1,1]` (Llama-3.1) | 200 | 200--0 | +100.0 | [100.0, 100.0] | 1.24e-60 | Table 5, App. C.1; OLMo 197--0; Phi-4 139--0 |
| Earlier `[3,1,2,3]` vs. `[1,3,2,3]` (DeepSeek-R1) | 200 | 22--3 | +9.5 | [5.0, 14.5] | 1.57e-04 | Fig. 2a; OLMo-2 17--2 (p=0.0036) |
| HumanEval Non-Space: Gate vs. Masked | 164 | 10--0 | +6.1 | [2.4, 9.8] | 0.00195 | Zero regressions |
| Held-Out 500 (batch 100): Gate vs. Strict | 500 | 150--11 | +27.8 | [23.4, 32.2] | 2.45e-32 | Tables 5, 7A; Hidden vs. Gate 16--6 (p=0.0525) |
| Held-Out 500 (batch 100): Gate vs. Pure Logit | 500 | 49--9 | +8.0 | [5.2, 11.0] | 8.96e-08 | Tables 5, 7A |
| Zero-Refit Mistral-Nemo / SP 32k: Gate vs. Strict | 250 | 79--2 | +30.8 | [24.8, 36.8] | 2.75e-21 | Tables 5, 7A; SP 32k 75--3 (p=5.24e-19) |
| Phi-4-14B Refit: Gate vs. Strict | 250 | 86--5 | +32.4 | [26.0, 38.8] | 3.98e-20 | Tables 5, 7A |
| Set-1 GSM8K: Split Demos vs. Word Control | 319 | 130--13 | +36.7 | [30.4, 42.6] | 1.90e-25 | Tables 5, 7B; Wrong arithmetic 133--7 |
| Set-2 GSM8K: Split Demos vs. Word Control | 319 | 143--6 | +43.0 | [37.3, 48.6] | 4.01e-35 | Tables 5, 7B; Valid vs. Wrong 23--16 (NS) |
| Phi-4-14B: Split Demos vs. Word Control | 250 | 71--16 | +22.0 | [15.2, 28.8] | 1.96e-09 | Tables 5, 7B; Wrong arithmetic 80--13 |
| SVAMP Strict: Split Demos vs. Zero-Shot | 700 | 165--95 | +10.0 | [5.6, 14.4] | 1.68e-05 | Tables 5, 7B; vs. Control 200--60 (+20.0 pp) |
| Reverse GSM8K: Piece Mean vs. Anchor Ridge | 250 | 79--7 | +28.8 | [22.8, 35.2] | 1.52e-16 | Tables 5, 8B; SVAMP 49--3; MGSM-zh 39--7 |
| Reverse GSM8K: Piece Mean vs. OMP-16 (locked) | 250 | 58--9 | +19.6 | [13.6, 25.6] | 6.81e-10 | Tables 5, 8B–C; Full swap 35--4 (p=3.4e-07) |
| Reverse GSM8K Full: NormCap Ridge vs. Raw | 250 | 79--2 | +30.8 | [25.2, 36.8] | 2.75e-21 | Tables 2, 5, 8C; NormCap OMP 35--4 (+12.4 pp) |
| Forward MGSM-zh: OMP-16 NormCap vs. Raw | 250 | 28--9 | +7.6 | [2.8, 12.4] | 2.56e-03 | Tables 5, 8C; Emit 29.0% -> 0.15% |
| Llama-3.1 ProjDigit vs. OMP (Numeric) | 250 | 59--1 | +23.2 | [18.0, 28.4] | 1.06e-16 | Tables 5, 9C; Cosine 0.150 -> 0.079 |
| Llama-3.1 ProjDigit vs. OMP (Joint) | 250 | 51--1 | +20.0 | [15.2, 25.2] | 2.35e-14 | Tables 5, 9C; vs. Unif. Rot 63--1 (+24.8 pp) |
| Phi-4-mini BaseC vs. OMP (Numeric) | 250 | 29--5 | +9.6 | [5.2, 14.0] | 3.86e-05 | Tables 5, 9C; Uncent. 26--3; Dig-c. 0--6 |
| GSM8K Swap: Piece Mean vs. 3-Step Ridge | 250 | 75--5 | +28.0 | [22.0, 34.4] | 4.25e-17 | Tables 5, 8B; 3-Step Mean/Ridge 56--7 |
| Llama-3.1 OMP Raw: Rotated vs. Unrotated (s1) | 250 | 78--2 | +30.4 | [24.8, 36.4] | 5.36e-21 | Tables 5, 9A; 3-seed +30.0 pp; Mix +8.3 pp |
| Phi-4-14B Cos 0.70: Rotated vs. Unrotated (s1) | 250 | 214--2 | +84.8 | [80.0, 89.2] | 4.45e-61 | Tables 5, 9A; 3-seed mean +84.9 pp |
| Phi-4-mini Piece Mean: Rotated vs. Unrotated (s1) | 250 | 182--0 | +72.8 | [67.2, 78.4] | 3.26e-55 | Tables 5, 9A; 5-seed mean +73.0 pp |
| Llama-3.1 Remove-U_digit vs. Unrotated (s1) | 250 | 163--4 | +63.6 | [57.2, 70.0] | 3.42e-43 | Tables 5, 10C; 3-seed +63.5 pp; Keep p=1.0 |
| OLMo-2 Remove-U_digit vs. Unrotated (s1) | 250 | 177--0 | +70.8 | [65.2, 76.4] | 1.04e-53 | Tables 5, 10C; 3-seed +71.2 pp; U_L0 p=0.625 |
| Qwen2.5 Chinese Remove-U_c vs. Unrotated (s1) | 250 | 1--168 | -66.8 | [-72.8, -60.8] | 4.54e-49 | Tables 5, 10C; 3-seed -66.9 pp; Keep p=0.503 |
| Llama-3.1 English Words Remove-U_c vs. Unrotated (s1) | 250 | 4--47 | -17.2 | [-22.4, -12.0] | 2.42e-10 | Tables 5, 10C; 3-seed -16.4 pp; vs. Rand 3--48 |
| Llama-3.1 Num. Piece Mean: Rotated vs. Unrotated | 250 | 36--3 | +13.2 | [8.8, 18.0] | 3.61e-08 | Tables 5, 9B; 3-seed +12.4 pp; Words 1--64 |
| Qwen2.5 Chinese: Rotated vs. Unrotated (s1) | 250 | 1--165 | -65.6 | [-71.6, -59.6] | 3.57e-48 | Tables 5, 9A; 3-seed mean -65.1 pp |
| CPT 0.5M (Llama-3.2-3B): Rotated vs. Unrotated | 250 | 76--8 | +27.2 | [20.8, 33.6] | 5.02e-15 | Tables 5, 12B; 5M 23--9; 10M 19--9 (NS) |
| CPT 5.0M (Phi-4-mini): Rotated vs. Unrotated | 250 | 20--6 | +5.6 | [2.0, 9.6] | 9.36e-03 | Tables 5, 12D; 0M 133--1; 1M 33--5 |
| Mixed CPT 5.0M (Llama-3.2-3B): Unif. vs. Unrotated | 250 | 51--15 | +14.4 | [8.4, 20.4] | 1.01e-05 | Tables 5, 12C; 0M Sel. 16--4; Sel. KL 0.89 |
| OMP CPT 5.0M (Llama-3.2-3B): ProjDigit vs. Raw | 250 | 31--14 | +6.8 | [1.6, 12.0] | 0.0161 | Tables 5, 12E; 0M 66--4; RotDigit 26--11 |
| OMP CPT 0.5M (Phi-4-mini): BaseC vs. Raw | 250 | 28--9 | +7.6 | [3.2, 12.4] | 2.56e-03 | Tables 5, 12E; 1M +5.2 pp (p=0.047); 5M NS |
| HumanEval 3k Retention: Exp. Mass vs. Top-1 | 164 | 29--7 | +13.4 | [6.7, 20.7] | 3.13e-04 | Tables 5, 14A; 59.1% vs. 45.7% |
| MATH-500 1.1k Retention: Exp. Mass vs. Top-1 | 200 | 19--1 | +9.0 | [5.0, 13.5] | 4.01e-05 | Tables 5, 14A; 42.0% vs. 33.0% |
| Full GSM8K 1,319 (batch 125): Native vs. Output Split | 1319 | 953--4 | +71.9 | [69.5, 74.4] | 5.73e-278 | Table 3C; Exact 78.3% -> 6.4% |
| Full GSM8K 1,319 (batch 125): ProjDigit vs. Raw OMP | 1319 | 332--23 | +23.4 | [20.9, 25.9] | 2.47e-71 | Tables 2, 3C, 5; Exact 8.1% -> 31.5% |
| Scaled HotpotQA 500: Native vs. Strict | 500 | 122--7 | +23.0 | [19.2, 27.0] | 3.11e-28 | Tables 5, 14B; 63.0% -> 40.0% |
| Scaled HotpotQA 500 (3k): Exp. Mass vs. Strict | 500 | 16--1 | +3.0 | [1.4, 4.8] | 2.75e-04 | Tables 5, 14B; 8.8% (20/228) gold cov. |
| Phase Transition Numbers 0.70: Rem-Uc vs. Unrot | 250 | 191--1 | +76.0 | [70.4, 81.2] | 6.15e-56 | Table 10D; 3-seed +76.8 pp; TgtKL 116x cut |
| Phase Transition Words raw: Rem-Uc vs. Unrot | 250 | 4--47 | -17.2 | [-22.4, -12.0] | 2.42e-10 | Table 10D; 3-seed -16.4 pp |
| Phase Transition Words 0.40: Rem-Uc vs. Unrot | 250 | 90--22 | +27.2 | [19.6, 34.8] | 5.97e-11 | Table 10D; 3-seed +34.4 pp; TgtKL 4.9x cut |
| Higher E_in LR 10x + ProjDigit vs. 10x Raw (5M) | 250 | 33--8 | +10.0 | [5.2, 14.8] | 1.12e-04 | Table 13C; 57.2% vs. 47.2% |
| Higher E_in LR 10x + ProjDigit vs. 1x ProjDigit (5M) | 250 | 43--14 | +11.6 | [6.0, 17.2] | 1.54e-04 | Table 13C; 57.2% vs. 45.6% |
| Full Table 1A GSM8K (Llama-3.1): Native vs. Output | 1319 | 974--4 | +73.5 | [71.1, 75.9] | 2.98e-284 | Table 4B; 79.5% -> 5.9%; In--Out 932--10 |
| Full Table 1A GSM8K (OLMo-2): Native vs. Output | 1319 | 1005--7 | +75.7 | [73.2, 78.0] | 9.69e-288 | Table 4B; 81.5% -> 5.8%; In--Out 707--15 |
| Full Table 1A GSM8K (Phi-4-14B): Native vs. Output | 1319 | 1095--3 | +82.8 | [80.7, 84.8] | <1e-300 | Table 4B; 87.5% -> 4.7%; In--Out 1041--6 |
| Full Table 1A HotpotQA (Llama-3.1): Native vs. Output | 7405 | 1811--107 | +23.0 | [21.9, 24.1] | <1e-300 | Table 4B; 61.8% -> 38.7%; Ent-5411 58.8% -> 30.2% |
| Full Table 1A TyDiQA-Ar (Llama-3.1): Native vs. Output | 921 | 278--26 | +27.4 | [24.1, 30.7] | 2.00e-54 | Table 4B; EM 36.0% -> 8.7%; CF1 71.0% -> 41.2% |
