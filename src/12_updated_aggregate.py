"""
Final six-model aggregation.

Combines:
    XGBoost
    LinearInterpolation
    LOCF
    BRITS
    SAITS
    CSDI
"""

import pandas as pd
from pathlib import Path
from importlib.machinery import SourceFileLoader as Loader

cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()

METRICS = [
    "MAE", "MSE", "RMSE", "R2", "sMAPE",
    "Accuracy", "Precision", "Recall", "F1",
]

EXPECTED_MODELS = [
    "XGBoost",
    "LinearInterpolation",
    "LOCF",
    "BRITS",
    "SAITS",
    "CSDI",
]


def _metric_summary(group):
    row = {}

    for metric in METRICS:
        values = pd.to_numeric(group[metric], errors="coerce").dropna()

        row[f"{metric}_mean"] = (
            float(values.mean()) if len(values) else float("nan")
        )

        row[f"{metric}_std"] = (
            float(values.std(ddof=1))
            if len(values) > 1
            else 0.0 if len(values) == 1
            else float("nan")
        )

        row[f"{metric}_n"] = int(len(values))

    return row


def summarise(raw, group_cols):
    rows = []

    for keys, group in raw.groupby(
        group_cols,
        dropna=False,
        sort=True,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_cols, keys))
        row.update(_metric_summary(group))
        rows.append(row)

    return pd.DataFrame(rows)


def validate_raw_results(raw):
    required = [
        "sensor",
        "model",
        "training_seed",
        "missingness_seed",
        "scenario",
        "requested_missing_rate_pct",
    ] + METRICS

    missing = [c for c in required if c not in raw.columns]

    if missing:
        raise ValueError(
            "Missing required columns:\n" + "\n".join(missing)
        )

    print("=" * 80)
    print("FINAL SIX-MODEL RAW RESULTS VALIDATION")
    print("=" * 80)
    print(f"Total rows: {len(raw):,}")

    print("\nRows per model:")
    print(
        raw["model"]
        .value_counts()
        .reindex(EXPECTED_MODELS)
    )

    absent = [
        model for model in EXPECTED_MODELS
        if model not in set(raw["model"])
    ]

    if absent:
        raise RuntimeError(
            "Missing model results: " + ", ".join(absent)
        )

    duplicate_cols = [
        "sensor",
        "model",
        "training_seed",
        "missingness_seed",
        "scenario",
        "requested_missing_rate_pct",
    ]

    duplicated = raw.duplicated(
        subset=duplicate_cols,
        keep=False,
    )

    if duplicated.any():
        raise RuntimeError(
            f"Found {int(duplicated.sum())} duplicated experimental rows."
        )

    print("\nMetric availability:")
    for metric in METRICS:
        print(
            f"{metric:12s}: "
            f"{raw[metric].notna().sum():,}/{len(raw):,}"
        )

    print("\nValidation passed.")


def main():
    metrics_dir = cfg.RESULTS_DIR / "metrics"
    summaries_dir = cfg.RESULTS_DIR / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        metrics_dir / "xgboost_all_raw.csv",
        metrics_dir / "baselines_raw.csv",
        metrics_dir / "brits_all_raw.csv",
        metrics_dir / "saits_all_raw.csv",
        metrics_dir / "csdi_all_raw.csv",
    ]

    frames = []

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)
        frames.append(df)
        print(f"Loaded: {path.name} | rows={len(df):,}")

    raw = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    validate_raw_results(raw)

    raw_output = metrics_dir / "all_models_raw.csv"
    raw.to_csv(raw_output, index=False)

    # Rate-specific mean ± std from underlying raw runs.
    rate_summary = summarise(
        raw,
        [
            "sensor",
            "model",
            "scenario",
            "requested_missing_rate_pct",
        ],
    )

    rate_output = summaries_dir / "all_models_mean_std.csv"
    rate_summary.to_csv(rate_output, index=False)

    # Scenario-level summary directly from raw observations.
    scenario_summary = summarise(
        raw,
        [
            "sensor",
            "model",
            "scenario",
        ],
    )

    scenario_output = summaries_dir / "paper_summary_by_scenario.csv"
    scenario_summary.to_csv(scenario_output, index=False)

    # Overall model summary for inspection only.
    overall = summarise(raw, ["model"])
    overall_output = summaries_dir / "overall_model_summary.csv"
    overall.to_csv(overall_output, index=False)

    print("\n" + "=" * 80)
    print("FINAL OUTPUTS")
    print("=" * 80)

    print(f"Combined raw : {raw_output}")
    print(f"Rate summary : {rate_output} | rows={len(rate_summary):,}")
    print(f"Scenario     : {scenario_output} | rows={len(scenario_summary):,}")
    print(f"Overall      : {overall_output} | rows={len(overall):,}")

    if len(rate_summary) != 540:
        raise RuntimeError(
            f"Expected 540 rate-specific rows, found {len(rate_summary)}."
        )

    if len(scenario_summary) != 90:
        raise RuntimeError(
            f"Expected 90 scenario-level rows, found {len(scenario_summary)}."
        )

    print("\nSix-model aggregation completed successfully.")


if __name__ == "__main__":
    main()
