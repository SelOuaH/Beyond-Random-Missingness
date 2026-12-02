import numpy as np
import pandas as pd
from pathlib import Path

def read_series(path, value_col):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    if value_col not in df.columns:
        raise ValueError(f"{value_col} not found in {path}")
    return df

def align_incomplete_to_complete(complete, incomplete, value_col):
    """
    Both files retain all timestamps; missing observations are represented by
    NaN in the incomplete file. Alignment is therefore timestamp-based.
    """
    if "timestamp" not in complete.columns or "timestamp" not in incomplete.columns:
        if len(complete) != len(incomplete):
            raise ValueError("Timestamp missing and lengths differ.")
        merged = complete.copy()
        merged["observed"] = incomplete[value_col].to_numpy()
    else:
        c = complete[["timestamp", value_col]].rename(columns={value_col: "ground_truth"})
        i = incomplete[["timestamp", value_col]].rename(columns={value_col: "observed"})
        merged = c.merge(i, on="timestamp", how="left", validate="one_to_one")

    if "ground_truth" not in merged.columns:
        merged["ground_truth"] = merged[value_col]

    merged["is_missing"] = merged["observed"].isna() & merged["ground_truth"].notna()
    return merged

def assert_no_original_missing(complete, value_col, label="complete"):
    n = int(complete[value_col].isna().sum())
    if n:
        raise ValueError(f"{label} contains {n} missing values; ground truth must be complete.")

def missing_only_arrays(aligned):
    m = aligned["is_missing"].to_numpy(bool)
    y_true = aligned.loc[m, "ground_truth"].to_numpy(float)
    return m, y_true

def calculate_tolerance(train_complete, value_col, ratio=0.10):
    x = train_complete[value_col].dropna().to_numpy(float)
    return float(ratio * np.median(np.abs(x)))
