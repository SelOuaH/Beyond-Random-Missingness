import pandas as pd
from pathlib import Path

from importlib.machinery import SourceFileLoader as Loader

# =============================================================================
# CONFIGURATION
# =============================================================================

cfg = Loader(
    "cfg",
    str(Path(__file__).with_name("01_config.py"))
).load_module()


# =============================================================================
# METRICS
# =============================================================================

METRICS = [
    "MAE",
    "MSE",
    "RMSE",
    "R2",
    "sMAPE",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def summarise_by_rate(raw):
    """
    Calculate mean and sample standard deviation for each:

        sensor × model × scenario × missingness rate

    All available experimental repetitions are retained.

    For XGBoost:
        5 training seeds × 3 missingness seeds = 15 observations

    For deterministic baselines:
        3 missingness seeds = 3 observations
    """

    group_cols = [
        "sensor",
        "model",
        "scenario",
        "requested_missing_rate_pct",
    ]

    rows = []

    for keys, group in raw.groupby(group_cols, dropna=False):

        row = dict(zip(group_cols, keys))

        for metric in METRICS:

            if metric not in group.columns:
                continue

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            ).dropna()

            if len(values) == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")

            elif len(values) == 1:
                row[f"{metric}_mean"] = values.iloc[0]
                row[f"{metric}_std"] = 0.0

            else:
                row[f"{metric}_mean"] = values.mean()
                row[f"{metric}_std"] = values.std(ddof=1)

        rows.append(row)

    return pd.DataFrame(rows)


def summarise_by_scenario(raw):
    """
    Calculate scenario-level mean and sample standard deviation directly
    from the RAW observations.

    Grouping:

        sensor × model × scenario

    Therefore, the statistics include all missingness rates and all available
    experimental repetitions.

    XGBoost:
        6 rates × 3 missingness seeds × 5 training seeds = 90 observations

    Deterministic baselines:
        6 rates × 3 missingness seeds = 18 observations

    IMPORTANT:
    The standard deviation is calculated from the underlying raw observations.
    It is NOT obtained by averaging the rate-specific standard deviations.
    """

    group_cols = [
        "sensor",
        "model",
        "scenario",
    ]

    rows = []

    for keys, group in raw.groupby(group_cols, dropna=False):

        row = dict(zip(group_cols, keys))

        for metric in METRICS:

            if metric not in group.columns:
                continue

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            ).dropna()

            if len(values) == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")

            elif len(values) == 1:
                row[f"{metric}_mean"] = values.iloc[0]
                row[f"{metric}_std"] = 0.0

            else:
                row[f"{metric}_mean"] = values.mean()
                row[f"{metric}_std"] = values.std(ddof=1)

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# VALIDATION
# =============================================================================

def validate_raw_results(raw):
    """
    Basic integrity checks before aggregation.
    """

    required_columns = [
        "sensor",
        "model",
        "training_seed",
        "missingness_seed",
        "scenario",
        "requested_missing_rate_pct",
    ] + METRICS

    missing_columns = [
        col for col in required_columns
        if col not in raw.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing_columns)
        )

    print("=" * 80)
    print("RAW RESULTS VALIDATION")
    print("=" * 80)

    print(f"Total raw rows: {len(raw):,}")

    print("\nModels:")
    print(raw["model"].value_counts().sort_index())

    print("\nSensors:")
    print(sorted(raw["sensor"].dropna().unique()))

    print("\nScenarios:")
    print(sorted(raw["scenario"].dropna().unique()))

    print("\nMissingness rates:")
    print(
        sorted(
            raw["requested_missing_rate_pct"]
            .dropna()
            .unique()
        )
    )

    # Check duplicate experimental configurations.
    duplicate_cols = [
        "sensor",
        "model",
        "training_seed",
        "missingness_seed",
        "scenario",
        "requested_missing_rate_pct",
    ]

    duplicates = raw.duplicated(
        subset=duplicate_cols,
        keep=False
    )

    if duplicates.any():

        duplicate_count = duplicates.sum()

        raise ValueError(
            f"Found {duplicate_count} duplicated experimental "
            f"configurations."
        )

    print("\nDuplicate experimental configurations: 0")

    # Check metric availability.
    print("\nMetric availability:")

    for metric in METRICS:

        n_valid = raw[metric].notna().sum()
        n_total = len(raw)

        print(
            f"{metric:12s}: "
            f"{n_valid:,}/{n_total:,} valid"
        )

    print("\nRAW RESULTS VALIDATION PASSED.")


# =============================================================================
# MAIN
# =============================================================================

def main():

    metrics_dir = cfg.RESULTS_DIR / "metrics"
    summaries_dir = cfg.RESULTS_DIR / "summaries"

    summaries_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------------------------------
    # Load raw result files
    # -------------------------------------------------------------------------

    xgb_path = metrics_dir / "xgboost_all_raw.csv"
    baseline_path = metrics_dir / "baselines_raw.csv"

    frames = []

    if xgb_path.exists():

        print(f"Loading: {xgb_path}")

        frames.append(
            pd.read_csv(xgb_path)
        )

    if baseline_path.exists():

        print(f"Loading: {baseline_path}")

        frames.append(
            pd.read_csv(baseline_path)
        )

    if not frames:

        raise FileNotFoundError(
            "No raw metric files found in:\n"
            f"{metrics_dir}"
        )

    # -------------------------------------------------------------------------
    # Combine raw results
    # -------------------------------------------------------------------------

    raw = pd.concat(
        frames,
        ignore_index=True
    )

    # -------------------------------------------------------------------------
    # Validate
    # -------------------------------------------------------------------------

    validate_raw_results(raw)

    # -------------------------------------------------------------------------
    # Preserve complete raw results
    # -------------------------------------------------------------------------

    raw_output = metrics_dir / "all_models_raw.csv"

    raw.to_csv(
        raw_output,
        index=False
    )

    print(
        f"\nSaved complete raw results:\n"
        f"{raw_output}"
    )

    # -------------------------------------------------------------------------
    # RATE-SPECIFIC SUMMARY
    # -------------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("CREATING RATE-SPECIFIC MEAN ± STD")
    print("=" * 80)

    rate_summary = summarise_by_rate(raw)

    rate_output = summaries_dir / "all_models_mean_std.csv"

    rate_summary.to_csv(
        rate_output,
        index=False
    )

    print(
        f"Saved:\n"
        f"{rate_output}"
    )

    print(
        f"Rows: {len(rate_summary):,}"
    )

    # -------------------------------------------------------------------------
    # SCENARIO-LEVEL SUMMARY
    # -------------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("CREATING SCENARIO-LEVEL MEAN ± STD")
    print("=" * 80)

    scenario_summary = summarise_by_scenario(raw)

    scenario_output = (
        summaries_dir /
        "paper_summary_by_scenario.csv"
    )

    scenario_summary.to_csv(
        scenario_output,
        index=False
    )

    print(
        f"Saved:\n"
        f"{scenario_output}"
    )

    print(
        f"Rows: {len(scenario_summary):,}"
    )

    # -------------------------------------------------------------------------
    # MODEL COUNTS
    # -------------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FINAL MODEL COVERAGE")
    print("=" * 80)

    model_counts = (
        raw.groupby("model")
        .size()
        .sort_index()
    )

    print(model_counts)

    # -------------------------------------------------------------------------
    # SUMMARY COVERAGE
    # -------------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("SUMMARY COVERAGE")
    print("=" * 80)

    print(
        "Rate-specific summary rows:",
        len(rate_summary)
    )

    print(
        "Scenario-level summary rows:",
        len(scenario_summary)
    )

    print("\nAggregation completed successfully.")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()