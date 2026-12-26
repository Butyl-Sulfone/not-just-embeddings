# Contributing

Contributions, bug reports, and reproducibility checks are welcome.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Verification Checks

Before opening a pull request, run the CPU-only verification suite (completes in under 5 seconds and requires no GPU):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/smoke_test.py
```

This verifies:
1. Python syntax compilation and AST local-import resolution across all modules in `src/`.
2. JSON integrity across all aggregated result ledgers (`results/*.json`) and diagnostic probes (`data/*.json`).
3. Mathematical invariants for `ProjDigit`, `BaseC`, `NormCap`, Gram-preserving shared orthogonal rotation, and Full-Softmax Expected Mass.
4. End-to-end vector figure regeneration for Figures 1–6.

## Pull Request Guidelines

- Keep changes focused and maintain deterministic seeds (`seed=42` for calibration/bootstrap; paired seeds `2027/2028/2029` for multi-seed controls).
- Do not commit model weights, large datasets, `__pycache__/` artifacts, or hardcoded local filesystem paths.
- Ensure GitHub Actions CI passes cleanly on your branch.
