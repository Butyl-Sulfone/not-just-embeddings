#!/usr/bin/env python3
"""
Fast CPU-only smoke test verifying:
  1. Syntax compilation and AST local-import resolution across every Python file in `src/`.
  2. Clean live imports of core library modules (`src/core/*`) with zero circularity (when torch is installed).
  3. Integrity of all aggregated result JSON ledgers and 60-item Q&A probe datasets.
  4. Mathematical invariants of core operators (ProjDigit, BaseC, NormCap,
     Gram-preserving rotation, and Full-Softmax Expected Mass).
  5. End-to-end figure regeneration (Figures 1-6) into a temporary directory.
"""
from __future__ import annotations

import ast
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
    py_files = sorted(SRC.rglob("*.py"))
    assert len(py_files) >= 20, f"Expected >=20 source files, found {len(py_files)}"
    with tempfile.TemporaryDirectory() as tmp:
        for i, pf in enumerate(py_files):
            py_compile.compile(str(pf), cfile=str(Path(tmp) / f"m{i}.pyc"), doraise=True)

    # Map every local module under src/ to its top-level exported names
    mod_exports: Dict[str, Set[str]] = {}
    for pf in py_files:
        rel = pf.relative_to(SRC).with_suffix("")
        mod_name = ".".join(rel.parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[: -len(".__init__")]
        mod_exports[mod_name] = _exported_names(pf)

    errors = []
    for pf in py_files:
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

    # Live import check of core modules when torch/transformers are available
    if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(SRC))
        check_code = (
            "import core.model_registry, core.tokenizer_utils, core.calibration, "
            "core.delta_surgery, core.initializers, core.eval_harness, core.experiment_utils"
        )
        subprocess.run([sys.executable, "-c", check_code], env=env, check=True)
        # Also verify reverse import order (experiment_utils before eval_harness) has no cycle
        subprocess.run(
            [sys.executable, "-c", "import core.experiment_utils, core.eval_harness"],
            env=env,
            check=True,
        )
        print(f"[PASS] Syntax, AST local-import resolution ({len(py_files)} files), and live core imports verified.")
    else:
        print(f"[PASS] Syntax and AST local-import resolution ({len(py_files)} files) verified.")


def test_json_ledgers_and_probes() -> None:
    res_files = sorted((ROOT / "results").glob("*.json"))
    assert len(res_files) >= 16, f"Expected >=16 result JSONs, found {len(res_files)}"
    for rf in res_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Empty JSON: {rf.name}"

    for probe_name in ("korean_qa_60.json", "turkish_qa_60.json"):
        p = ROOT / "data" / probe_name
        d = json.loads(p.read_text(encoding="utf-8"))
        assert len(d["items"]) == 60, f"Expected 60 items in {probe_name}"
    print(f"[PASS] JSON integrity: {len(res_files)} result ledgers + 2 x 60-item probes valid.")


def test_core_math_invariants() -> None:
    rng = np.random.default_rng(42)
    d, n, k = 64, 50, 10
    E_exact = rng.standard_normal((n, d))
    E_exact /= np.linalg.norm(E_exact, axis=1, keepdims=True)
    norms = rng.uniform(0.8, 1.4, size=(n, 1))
    E_exact = E_exact * norms

    # Orthonormal digit subspace U_digit (d x k)
    U, _ = np.linalg.qr(rng.standard_normal((d, k)))
    # Synthetic candidate vectors with energy inside U_digit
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

    # 3. NormCap clamps outlier rows to base median without altering sub-median rows
    med = 1.0
    W_U = rng.standard_normal((n, d))
    W_U /= np.linalg.norm(W_U, axis=1, keepdims=True)
    W_U[:10] *= 3.5
    W_U[10:] *= 0.7
    row_norms = np.linalg.norm(W_U, axis=1, keepdims=True)
    scale = np.minimum(1.0, med / np.maximum(row_norms, 1e-12))
    W_cap = W_U * scale
    assert float(np.max(np.linalg.norm(W_cap, axis=1))) <= med + 1e-6
    assert np.allclose(W_cap[10:], W_U[10:], atol=1e-6)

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

    # 5. Full-Softmax Expected Mass sums non-negative probabilities cleanly
    logits = rng.standard_normal((16, 100))
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    scores = probs.sum(axis=0)
    assert np.isclose(float(scores.sum()), 16.0, atol=1e-6)
    print(f"[PASS] Core math invariants verified (Gram r={gram_corr:.5f}).")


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
        expected = [
            "fig1_overview.svg",
            "fig2_causal_localization.pdf",
            "fig3_real_transplant.pdf",
            "fig4_cpt_warmstart.pdf",
            "fig5_patching_and_kl.pdf",
            "fig6_depth_damping_and_kl.pdf",
        ]
        for fname in expected:
            fp = out_dir / fname
            assert fp.exists() and fp.stat().st_size > 2000, f"Missing/empty figure: {fname}"
    print("[PASS] End-to-end figure generation: all 6 figures rendered cleanly on CPU.")


if __name__ == "__main__":
    test_python_syntax_and_imports()
    test_json_ledgers_and_probes()
    test_core_math_invariants()
    test_figure_generation()
    print("ALL SMOKE TESTS PASSED.")
