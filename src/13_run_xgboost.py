"""
Recommended execution order:

1) python 02_prepare_validation.py
2) python 08_tune_xgboost.py
3) python 09_evaluate_xgboost.py
4) python 11_baselines.py
5) python 12_aggregate.py

This wrapper executes the complete XGBoost benchmark.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

steps = [
    "02_prepare_validation.py",
    "08_tune_xgboost.py",
    "09_evaluate_xgboost.py",
    "11_baselines.py",
    "12_aggregate.py",
]

for step in steps:
    print("\n" + "=" * 80)
    print(f"RUNNING {step}")
    print("=" * 80)
    result = subprocess.run([sys.executable, str(HERE / step)])
    if result.returncode != 0:
        raise SystemExit(f"{step} failed with exit code {result.returncode}")

print("\nXGBoost benchmark completed.")
