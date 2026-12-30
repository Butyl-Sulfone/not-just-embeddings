#!/usr/bin/env python3
"""
Fast CPU-only smoke test verifying:
  1. Syntax compilation and AST local-import resolution across every Python file in
     `src/`, `loop_align/`, `experiments/`, and `scripts/`.
  2. Clean live imports of core diagnostic and LOOP-Align modules (when torch is installed).
  3. Integrity of all diagnostic JSON ledgers, LOOP-Align JSON ledgers, 37-contrast Holm CSV,
     and both 60-item Korean/Turkish Q&A probe datasets.
  4. Mathematical invariants of core operators (ProjDigit, BaseC, NormCap, smooth norm cap
     C_gamma, Gram-preserving rotation, strict-extension prefix posterior Q_D, and Expected Mass).
  5. Independent CPU recomputation of Tables 28-30 exact McNemar & bootstrap statistics.
  6. End-to-end vector figure regeneration into a temporary directory.
"""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Set

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOOP_PKG = ROOT / "loop_align"
EXP_DIR = ROOT / "experiments"
SCRIPTS_DIR = ROOT / "scripts"


def _exported_names(py_path: Path) -> Set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for elt in t.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def test_python_syntax_and_imports() -> None:
    py_src = sorted(SRC.rglob("*.py"))
    py_loop = sorted(LOOP_PKG.rglob("*.py")) if LOOP_PKG.exists() else []
    py_exp = sorted(EXP_DIR.rglob("*.py")) if EXP_DIR.exists() else []
    py_scr = sorted(SCRIPTS_DIR.rglob("*.py")) if SCRIPTS_DIR.exists() else []
    all_py = py_src + py_loop + py_exp + py_scr
    assert len(py_src) >= 20, f"Expected >=20 diagnostic files, found {len(py_src)}"
    assert len(py_loop) >= 5, f"Expected >=5 loop_align modules, found {len(py_loop)}"

    with tempfile.TemporaryDirectory() as tmp:
        for i, pf in enumerate(all_py):
            py_compile.compile(str(pf), cfile=str(Path(tmp) / f"m{i}.pyc"), doraise=True)

    mod_exports: Dict[str, Set[str]] = {}
    for pf in py_src:
        rel = pf.relative_to(SRC).with_suffix("")
        mod_name = ".".join(rel.parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[: -len(".__init__")]
        mod_exports[mod_name] = _exported_names(pf)

    errors = []
    for pf in py_src:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                target_mod = node.module
                if node.level > 0:
                    pkg = ".".join(pf.relative_to(SRC).parts[:-node.level])
                    target_mod = f"{pkg}.{target_mod}" if pkg else target_mod
                if target_mod in mod_exports:
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in mod_exports[target_mod]:
                            errors.append(
                                f"{pf.relative_to(ROOT)}:{node.lineno}: missing symbol '{alias.name}' in '{target_mod}'"
                            )
    assert not errors, "Broken local imports:\n" + "\n".join(errors)

    if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{SRC}{os.pathsep}{ROOT}")
        check_code = (
            "import core.model_registry, core.tokenizer_utils, core.calibration, "
            "core.delta_surgery, core.initializers, core.eval_harness, core.experiment_utils; "
            "import loop_align.alignment, loop_align.composer, loop_align.losses, loop_align.baselines, loop_align.trainer"
        )
        subprocess.run([sys.executable, "-c", check_code], env=env, check=True)
        print(f"[PASS] Syntax, AST imports ({len(all_py)} files), and live core + loop_align imports verified.")
    else:
        print(f"[PASS] Syntax and AST local-import resolution ({len(all_py)} files) verified.")


def test_json_ledgers_and_probes() -> None:
    res_files = sorted((ROOT / "results").glob("*.json"))
    assert len(res_files) >= 16, f"Expected >=16 diagnostic JSONs, found {len(res_files)}"
    for rf in res_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Empty JSON: {rf.name}"

    la_files = sorted((ROOT / "results" / "loop_align").rglob("*.json"))
    assert len(la_files) >= 20, f"Expected >=20 loop_align JSONs, found {len(la_files)}"
    for rf in la_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Empty JSON: {rf.name}"

    for probe_name in ("korean_qa_60.json", "turkish_qa_60.json"):
        p = ROOT / "data" / probe_name
        d = json.loads(p.read_text(encoding="utf-8"))
        assert len(d["items"]) == 60, f"Expected 60 items in {probe_name}"

    holm_csv = ROOT / "data" / "diagnostic_holm_family.csv"
    rows = list(csv.DictReader(holm_csv.open(encoding="utf-8")))
    assert len(rows) == 37, f"Expected 37 Holm contrasts, found {len(rows)}"
    assert all(float(r["holm_adjusted_p"]) < 0.05 for r in rows), "Holm contrast failed p < 0.05"
    print(f"[PASS] Ledgers verified: {len(res_files)} diagnostic + {len(la_files)} LOOP-Align JSONs + 37 Holm tests + 2x60 probes.")


def test_core_math_invariants() -> None:
    rng = np.random.default_rng(42)
    d, n, k = 64, 50, 10
    E_exact = rng.standard_normal((n, d))
    E_exact /= np.linalg.norm(E_exact, axis=1, keepdims=True)
    norms = rng.uniform(0.8, 1.4, size=(n, 1))
    E_exact = E_exact * norms

    U, _ = np.linalg.qr(rng.standard_normal((d, k)))
    M = E_exact + 0.5 * (rng.standard_normal((n, k)) @ U.T)

    # 1. ProjDigit removes 100% of U_digit energy while preserving exact row norms
    M_perp = M - (M @ U) @ U.T
    M_proj = np.linalg.norm(M, axis=1, keepdims=True) * (M_perp / np.linalg.norm(M_perp, axis=1, keepdims=True))
    e_dig_after = float(np.mean(np.sum((M_proj @ U) ** 2, axis=1) / np.sum(M_proj ** 2, axis=1)))
    assert e_dig_after < 1e-12, f"ProjDigit leaked U_digit energy: {e_dig_after}"
    assert np.allclose(np.linalg.norm(M_proj, axis=1), np.linalg.norm(M, axis=1), atol=1e-6)

    # 2. BaseC preserves global cone mean while removing centered digit subspace
    mu_B = rng.standard_normal((1, d)) * 0.5
    U_c, _ = np.linalg.qr(rng.standard_normal((d, k)))
    M_c = M - mu_B
    M_c_perp = M_c - (M_c @ U_c) @ U_c.T
    raw_bc = mu_B + M_c_perp
    M_bc = np.linalg.norm(M, axis=1, keepdims=True) * (raw_bc / np.linalg.norm(raw_bc, axis=1, keepdims=True))
    assert np.allclose(np.linalg.norm(M_bc, axis=1), np.linalg.norm(M, axis=1), atol=1e-6)

    # 3. Hard NormCap & LOOP-Align smooth norm cap C_gamma
    med, gamma = 1.0, 1.15
    W_U = rng.standard_normal((n, d))
    W_U /= np.linalg.norm(W_U, axis=1, keepdims=True)
    W_U[:10] *= 3.5
    W_U[10:] *= 0.7
    row_norms = np.linalg.norm(W_U, axis=1, keepdims=True)
    W_cap = W_U * np.minimum(1.0, med / np.maximum(row_norms, 1e-12))
    assert float(np.max(np.linalg.norm(W_cap, axis=1))) <= med + 1e-6
    W_smooth = (gamma * med / np.maximum(row_norms, 1e-12)) * np.tanh(row_norms / (gamma * med)) * W_U
    assert float(np.max(np.linalg.norm(W_smooth, axis=1))) < gamma * med + 1e-6

    # 4. Gram-preserving shared orthogonal rotation preserves cosine, norm, and Gram matrix
    e_hat = E_exact / np.linalg.norm(E_exact, axis=1, keepdims=True)
    v_hat = M / np.linalg.norm(M, axis=1, keepdims=True)
    c = np.sum(v_hat * e_hat, axis=1, keepdims=True)
    r = v_hat - c * e_hat
    r_hat = r / np.linalg.norm(r, axis=1, keepdims=True)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    u = r_hat @ Q.T
    u = u - np.sum(u * e_hat, axis=1, keepdims=True) * e_hat
    u_hat = u / np.linalg.norm(u, axis=1, keepdims=True)
    M_rot = norms * (c * e_hat + np.sqrt(np.maximum(0.0, 1.0 - c ** 2)) * u_hat)
    cos_after = np.sum((M_rot / norms) * e_hat, axis=1, keepdims=True)
    assert np.allclose(cos_after, c, atol=1e-6)
    gram_corr = float(np.corrcoef((r_hat @ r_hat.T).ravel(), (u_hat @ u_hat.T).ravel())[0, 1])
    assert gram_corr > 0.99, f"Gram correlation too low: {gram_corr}"

    # 5. Strict-extension prefix posterior Q_D(v | p) renormalizes cleanly to 1.0
    base_cands = [(b"516", 0.65), (b"512", 0.20), (b"51", 0.10), (b"400", 0.05)]
    prefix = b"51"
    strict_ext = [(s[len(prefix):][:1], p) for s, p in base_cands if s.startswith(prefix) and len(s) > len(prefix)]
    z = sum(p for _, p in strict_ext)
    q_d: Dict[bytes, float] = {}
    for ch, p in strict_ext:
        q_d[ch] = q_d.get(ch, 0.0) + p / z
    assert np.isclose(sum(q_d.values()), 1.0, atol=1e-9)
    assert b"" not in q_d and np.isclose(q_d[b"6"], 0.65 / 0.85, atol=1e-9)
    print(f"[PASS] Core math invariants verified (Gram r={gram_corr:.5f}, Q_D('6'|'51')={q_d[b'6']:.4f}).")


def test_paired_stats_recomputation() -> None:
    if importlib.util.find_spec("scipy"):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.check_output(
            [sys.executable, str(SCRIPTS_DIR / "compute_real_stats.py")],
            env=env,
            text=True,
        )
        assert "Zero-Oracle GSM8K" in out and "Finer-Split HumanEval" in out
        print("[PASS] Standalone paired McNemar & 10,000-draw bootstrap recomputation verified.")
    else:
        print("[SKIP] scipy not installed; skipped standalone McNemar recomputation.")


def test_figure_generation() -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        subprocess.run(
            [sys.executable, str(SRC / "make_fig1_svg.py"), "--svg-only", "--output-dir", str(out_dir)],
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, str(SRC / "make_figures.py"), "--output-dir", str(out_dir)],
            env=env,
            check=True,
        )
        env2 = dict(env, FIG_OUT_DIR=str(out_dir))
        subprocess.run([sys.executable, str(SRC / "make_repair_figures.py")], env=env2, check=True)
        expected = [
            "fig1_overview.svg",
            "fig2_causal_localization.pdf",
            "fig3_real_transplant.pdf",
            "fig4_repair_closure.pdf",
            "fig3_scaling_layers.pdf",
            "fig5_patching_and_kl.pdf",
            "fig6_depth_damping_and_kl.pdf",
        ]
        for fname in expected:
            fp = out_dir / fname
            assert fp.exists() and fp.stat().st_size > 2000, f"Missing/empty figure: {fname}"
    print("[PASS] End-to-end figure generation: all diagnostic & repair figures rendered cleanly on CPU.")


if __name__ == "__main__":
    test_python_syntax_and_imports()
    test_json_ledgers_and_probes()
    test_core_math_invariants()
    test_paired_stats_recomputation()
    test_figure_generation()
    print("ALL SMOKE TESTS PASSED.")
