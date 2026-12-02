"""
Create the fixed validation benchmark ONCE.

Why this exists:
The current metadata contains train and test missingness files, but no
separate validation-missingness files. Hyperparameters must not be selected
on complete validation values. Therefore this script creates deterministic,
reusable validation files from the already complete validation split.

It never modifies the original complete files.
It never modifies the existing test files.
Re-running without --force leaves existing validation files unchanged.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from importlib.machinery import SourceFileLoader
cfg = SourceFileLoader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()

def inject_random_missing(df, value_col, rate_pct, seed):
    out = df.copy()
    rng = np.random.default_rng(seed)
    n = len(out)
    n_missing = int(round(n * rate_pct / 100.0))
    idx = rng.choice(n, size=n_missing, replace=False)
    out.loc[out.index[idx], value_col] = np.nan
    return out, n_missing

def main(force=False):
    rows = []

    for sensor, spec in cfg.SENSORS.items():
        source = spec["complete_validation"]
        if not source.exists():
            raise FileNotFoundError(source)

        complete = pd.read_csv(source)
        if "timestamp" in complete.columns:
            complete["timestamp"] = pd.to_datetime(complete["timestamp"], errors="raise")

        value_col = spec["value_column"]
        out_dir = cfg.DATA_MISSING_DIR / sensor / "validation"

        for rate in cfg.VALIDATION_RATES:
            for seed in cfg.VALIDATION_SEEDS:
                filename = f"{value_col}_validation_random_{rate}pct_seed{seed}.csv"
                path = out_dir / filename
                if path.exists() and not force:
                    masked = pd.read_csv(path)
                    n_missing = int(masked[value_col].isna().sum())
                else:
                    masked, n_missing = inject_random_missing(
                        complete, value_col, rate, seed
                    )
                    out_dir.mkdir(parents=True, exist_ok=True)
                    masked.to_csv(path, index=False)

                rows.append({
                    "sensor": sensor,
                    "split": "validation",
                    "scenario": "random_validation",
                    "missing_rate_pct": rate,
                    "seed": seed,
                    "duration_hours": np.nan,
                    "n_observations": len(masked),
                    "n_missing": n_missing,
                    "actual_missing_rate_pct": 100.0 * n_missing / len(masked),
                    "file": str(path),
                })

    metadata = pd.DataFrame(rows)
    metadata.to_csv(
        cfg.RESULTS_DIR / "validation" / "validation_metadata.csv",
        index=False
    )
    print("Validation benchmark ready.")
    print(f"Metadata: {cfg.RESULTS_DIR / 'validation' / 'validation_metadata.csv'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(force=args.force)
