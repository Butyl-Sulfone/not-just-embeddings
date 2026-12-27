# Supplementary Tables & Auxiliary Controls

This document preserves auxiliary experiments, diagnostic sanity checks, and secondary batch-size/parser audits complementing the main paper (Tables 1–2) and Appendix (Tables 3–14).

## S1. Batch-Size (`bfloat16` Left-Padding) & Answer-Parser Audit (`n = 500` Held-Out GSM8K)

Left-padded `bfloat16` batched decoding introduces small numerical drift (`0.4--2.8` pp on native baselines, up to `4--5` pp on fragile perturbed single-arm baselines) across batch sizes `64`, `100`, and `125`. Every paired contrast in the paper holds batch size, prompt wrapper, token cap, and parser strictly fixed.

- **Primary Unified `n = 500` Cohort (Fig. 2b, Appendix Table 7A, Appendix Table 5, batch 100):**
  - Strict Donor Baseline: `7.6%` (`38/500`, Truncated `42.2%`, Over-Ext. `0.2%`, Runaway `0.0%`)
  - Pure Logit Gate (14 features): `27.4%` (`137/500`); MaxRun-3 Guarded Pure Logit: `28.4%` (`142/500`)
  - Calibrated Logit+Prefix Gate (23 features): `35.4%` (`177/500`, `+27.8` pp vs. Strict, McNemar `150--11`, `p = 2.45e-32`, 95% CI `[23.4, 32.2]`, Truncated `16.0%`, Over-Ext. `10.2%`, Runaway `0.6%`, `99.05%` step clearance over `15,884` triggers)
  - Penultimate Hidden Gate (layer `L-2`): `37.4%` (`187/500`, Runaway `4.4%`; vs. Logit+Prefix `16--6`, McNemar `p = 0.0525`, NS)
  - Strict `####` Parser Sensitivity (first-marker vs. final-marker on batch 100): `28.0%` vs. `24.0%` (`4.0` pp strict-format spread; headline answer accuracy `35.4%` unaffected).
- **Secondary Validation-Locked Cohort (batch 125, `n = 500`):**
  - Strict Donor Baseline: `8.6%`
  - Unguarded Pure Logit Gate (`tau = 0.9967`): `11.6%` (`0.0%` runaway)
  - MaxRun-3 Guarded Pure Logit (`tau = 0.2451`): `33.0%` (`0.4%` runaway, `19.8%` over-extension)
  - Calibrated Logit+Prefix Gate (`tau = 0.6384`): `36.0%` (`0.6%` runaway, `13.4%` over-extension; vs. Pure Logit `133--11`, `p = 9.13e-28`)
  - Penultimate Hidden Gate (batch 125): `38.8%`

## S2. Six-Arm Counterfactual Gate Replay & Syntax Ablations

- **Counterfactual Replay (`Llama-3.1-8B`, `n = 500`, batch 100):** Triggering only at boundary-suppression steps accounts for `59.7%` of the net accuracy gain before full-chain triggers reach `35.4%`.
- **Syntax & Order Ablations (`Llama-3.1-8B`, `n = 319`):**
  - Matched-byte word-split placebo: `16.0%`
  - Shuffled bag of split digits: `24.5%`
  - Bijective digit-to-digit scrambled split demonstrations: `42.0%`
  - Stripping `####` answer markers from split demonstrations: `47.3%`
  - Full split demonstrations (valid / wrong arithmetic): `51.4%` / `50.2%`

## S3. Auxiliary Surface Detours, Non-Numeric Literals, Linear Probes, & 25M Partial CPT

- **Spontaneous Surface Detours Under Frozen Masking:**
  - `OLMo-2-7B` emits spaced digits (`1 8 0`) on `58.4%` of masked GSM8K rollouts.
- **Whole-Answer 5-Fold Linear Probes (`N = 1,000`):** Native `99.2%` (Llama-3.1) / `93.6%` (OLMo-2) -> Strict Donor `16.5%` / `0.5%` -> Restored `1.1k` multi-digit vocabulary `98.3%` / `90.7%`.
- **Non-Numeric Literal Split Probes (`://`, `.json`, `return`, `import`):** Native completion `32.6%--99.9%` -> Masked greedy `0.0%` across all 8 model-literal pairs -> Conditional ranking `100.0%` on 7/8 pairs -> Uniform bias restores `100.0%` on 3/4 Llama-3.1 literals (`0.0%` on OLMo-2).
- **25M Partial-Parameter CPT Reference (`Llama-3.1-8B`, embeddings + top 4 layers):** Recovers strict-donor GSM8K from `6.4%` to `68.0%` against `84.8%` native.

## S4. Complete Benchmark Slice & Provenance Ledger (Backing Appendix Table 3A)

| Benchmark / Slice | Size | Exact Indices / Source | Fitting Used? | Paper Reference |
|---|---|---|---|---|
| GSM8K-train calibration | 300 + 200 | Disjoint train split (`[0:300]` fit, `[300:500]` val) | Gate & thresholds | Section 5.2, Appendix B.1 & C.2 |
| Calibration text streams | 320 / 120 / 150 | 80 GSM8K-train, 40 typed Python stdlib + 40 MBPP-train, 80 ARC, 80 FineWeb-Edu (0% test overlap); plus 120 sanitized MBPP-train & 150/lang TyDiQA-train | Expected Mass | Section 7.3, Table 14 |
| GSM8K-test zero-shot | 250 | `GSM8K-test[0:250]` (1.1k English words from disjoint `[250:550]`; 0% CPT overlap) | None | Table 1A, Table 7A, Sections 6–7 |
| GSM8K-test held-out | 500 | `GSM8K-test[500:1000]` (disjoint from `[0:250]` and `[1000:1319]`) | None | Figure 2b, Table 7A |
| GSM8K-test tail | 319 | `GSM8K-test[1000:1319]` (disjoint tail) | None | Table 7A–B |
| Full official GSM8K | 1,319 | All official `GSM8K-test` items (`batch 125` Llama-3.1 + `batch 64` 2x2 across Llama-3.1, OLMo-2, Phi-4-14B) | None | Table 3C, Table 4B, Table 2 |
| SVAMP; MGSM; HumanEval | 1,000; 250; 164 | Full official test sets (SVAMP: 300 in Table 7A + 700 in Table 7B) | None | Table 1A, Tables 6, 7, 10C, 14A |
| MBPP-257; MATH-500 | 257; 200 | Official sanitized MBPP test (`n=257`) & MATH-500 `[0:200]` | None | Table 1A, Table 2, Table 14A,C |
| TyDiQA-GoldP (5 langs) | 250 / lang; 921 Ar | Official dev splits (250/lang Ar, Ru, Ko, Fi, Te + full 921 Arabic dev; disjoint Ar Wiki for prose CPT) | None | Table 1A, Table 4B, Tables 6D, 10C, 13B, 14C |
| HotpotQA Chat QA | 150; 500; 7,405 | Official distractor val (`[0:150]`, `[0:500]`, & full `7,405`; 0% FineWeb overlap) | None | Table 1A, Table 4B, Tables 2, 6D, 13B, 14B |
| Korean & Turkish probes | 60 each | Released `data/korean_qa_60.json` & `data/turkish_qa_60.json` (MIT) | None | Table 5, Appendices B.1 & C.1 |
| Copying & 4-Script stems | 200 / 100 | Deterministic synthetic prompts (`seed=42`) | None | Table 1B, Fig. 1b, Fig. 2a, Table 6B–C |

## S5. Target-Free Digit-Subspace De-Collision Controls (`U_digit`, `rank = 10`)

Forming the 10-dimensional orthonormal basis `U_digit = orth(E_base['0'..'9'])` solely from base single-digit rows, we evaluate `RotDigit` (strictly lower static cosine than `Blend-50`) and `ProjDigit` across numeric-only and mixed-class perturbations (`n = 250`):

| Model & Evaluation Arm (`n = 250`) | Exact Ceiling | Unrotated | Target-Free `RotDigit` | Target-Free `ProjDigit` | Exact McNemar (`RotDigit` vs. Unrot.) |
|---|---:|---:|---:|---:|---|
| Llama-3.1-8B Numeric GSM8K | `85.2%` | `18.0%` | **`68.4%`** (`+50.4` pp) | **`80.0%`** (`+62.0` pp) | `129--3`, `p = 1.41e-34`, CI `[44.0, 56.8]` |
| OLMo-2-7B Numeric GSM8K | `84.0%` | `9.2%` | **`63.2%`** (`+54.0` pp) | **`77.6%`** (`+68.4` pp) | `136--1`, `p = 1.58e-39`, CI `[47.6, 60.4]` |
| Llama-3.1-8B Joint GSM8K (Num+Words) | `85.2%` | `8.4%` | **`23.2%`** (`+14.8` pp) | **`32.8%`** (`+24.4` pp) | `45--8`, `p = 2.37e-7`, CI `[9.6, 20.4]` |
| OLMo-2-7B Joint GSM8K (Num+Words) | `84.0%` | `7.2%` | **`41.6%`** (`+34.4` pp) | **`52.0%`** (`+44.8` pp) | `89--3`, `p = 5.24e-23`, CI `[28.0, 40.8]` |
| Llama-3.1-8B Joint MGSM-zh (Num+ZH) | `61.6%` | `14.4%` | **`33.2%`** (`+18.8` pp) | **`38.0%`** (`+23.6` pp) | `59--12`, `p = 1.35e-8`, CI `[12.8, 24.8]` |

## S6. Intermediate 0.5M / 1.0M / 2.0M OMP-16 CPT Checkpoints (Backing Appendix Table 12E)

Full checkpoint trajectories (`0M--5M` unique tokens, `GSM8K [0:250]`, batch 125, 384 max tokens):

| Model & Checkpoint | Unproj. OMP (%) | `ProjDigit`/`BaseC` (%) | `RotDigit` (%) | TgtKL (U / P) | `E_dig` (U / P) |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-3B 0.0M | 8.0 | **32.8** | 12.8 | 0.710 / 0.441 | 0.380 / 0.000 |
| Llama-3.2-3B 0.5M | 30.4 | **36.8** | 35.6 | 0.280 / 0.286 | 0.379 / 0.000 |
| Llama-3.2-3B 1.0M | 36.0 | **40.0** | 39.6 | 0.333 / 0.335 | 0.379 / 0.000 |
| Llama-3.2-3B 2.0M | 39.6 | 44.4 | **46.4** | 0.356 / 0.363 | 0.379 / 0.000 |
| Llama-3.2-3B 5.0M | 39.6 | **46.4** | 45.6 | 0.370 / 0.373 | 0.379 / 0.000 |
| Phi-4-mini 0.0M (`BaseC`) | 5.6 | **15.6** | n/a | 0.665 / 0.950 | 0.830 / 0.230 |
| Phi-4-mini 0.5M (`BaseC`) | 16.4 | **24.0** | n/a | 0.311 / 0.383 | 0.830 / 0.230 |
| Phi-4-mini 1.0M (`BaseC`) | 23.6 | **28.8** | n/a | 0.297 / 0.348 | 0.830 / 0.230 |
| Phi-4-mini 2.0M (`BaseC`) | 33.2 | 31.6 | n/a | 0.274 / 0.319 | 0.830 / 0.230 |
| Phi-4-mini 5.0M (`BaseC`) | 37.2 | **37.6** | n/a | 0.268 / 0.311 | 0.830 / 0.230 |

## S7. Left-Padded `bfloat16` Batch-Size & Parser Protocol Reconciliation

Across independent single-arm runs on GSM8K, left-padded `bfloat16` reduction order and 384-token first-marker vs. 320-token final-marker parsing induce small absolute shifts while leaving paired gaps invariant:

| Setting | Protocol A | Protocol B | Shift | Paired Contrast Invariance |
|---|---|---|---|---|
| Llama-3.1-8B Native `[0:250]` | Batch 64 (84.8%) | Batch 125 (85.2%) | +0.4 pp | Exact 2x2 drop unchanged (-79.6 pp) |
| Llama-3.1-8B Held-Out `[500:1000]` | Batch 100 (7.6% -> 35.4%) | Batch 125 (8.6% -> 36.0%) | +1.0 / +0.6 pp | Gate vs. Strict +27.8 vs. +27.4 pp |
| Qwen2.5 -> L3.1Tok Full `E+W_U` (`[0:250]`) | 384 tok first-marker (Mean 81.2, OMP 68.8, Ridge 50.4) | 320 tok final-marker (Mean 80.0, OMP 67.6, Ridge 49.2) | -1.2 pp uniformly | Paired gaps invariant (-12.4 / -30.8 pp; identical 35--4 / 79--2 McNemar counts) |
| Phi-4-mini `BaseC` 0M (`[0:250]`) | 320 max tokens (15.2%, Table 9C) | 384 max tokens (15.6%, Table 12E) | +0.4 pp (1/250) | Both highly significant (`p=3.86e-5` vs. `2.24e-5`) |
